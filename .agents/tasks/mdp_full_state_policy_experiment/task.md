---
title: Full-State Linear Policy Experiment & Consolidate MDP Docs
doc_type: Task
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Task: `mdp_full_state_policy_experiment`

## Task Metadata

- **Name:** `mdp_full_state_policy_experiment`
- **Status:** `Done`
- **Owner:** `notworLe`
- **Pipeline:** `MODEL_PIPELINE.md` *(Controlled Experiment & Documentation)*
- **Version:** `0.1.0`
- **Priority:** `Medium`

---

## Objective

1. Thêm policy tuyến tính toàn trạng thái `a = 1 if (theta + theta_dot + 0.05*x + 0.1*x_dot) > 0 else 0` vào core tái sử dụng `src/rl/policies.py` và chạy thí nghiệm có kiểm soát trên `CartPole-v1` (`20` episodes, `seed=42..61`, cùng điều kiện với 2 policy trước).
2. Gom toàn bộ tài liệu thực nghiệm MDP từ đầu tới nay vào `docs/mdp/` (ngắn gọn, súc tích: mỗi bước làm gì, bảng so sánh 3 policy và phân tích ngắn cho policy mới).

---

## Background

Ở thí nghiệm trước (`AngleVelocityPolicy`: `theta + theta_dot > 0`), gậy được giữ ổn định quanh `0° ± 0.5°` (`18/20` đạt `500` bước) nhưng `2/20` episode bị `terminated=True` do trôi vị trí xe vượt `|x| > 2.4`. Thí nghiệm lần này bổ sung thêm thành phần hồi tiếp theo vị trí & vận tốc xe (`+ 0.05*x + 0.1*x_dot`) để kiểm chứng giả thuyết khắc phục lỗi trôi xe.

---

## Inputs

- **Environment:** `CartPole-v1`, state `[x, x_dot, theta, theta_dot]`, `20` episodes, `seed=42..61`.
- **Policy mới:** `a = 1 if (0.05*x + 0.1*x_dot + theta + theta_dot) > 0 else 0`.
- **Baselines đã có (cùng `seed=42..61`):**
  - `ConstantActionPolicy(0)` (`mean = 9.50` steps, `20/20 terminated`)
  - `AngleVelocityPolicy` (`mean = 485.75` steps, `2/20 terminated`, `18/20 truncated`)
- **Tài liệu hiện có cần gom sang `docs/mdp/`:** `docs/pipelines/experiment.md`.

---

## Problem Definition

- **Task:** Cài đặt `LinearStatePolicy` tái sử dụng trong `src/rl/policies.py`, chạy thí nghiệm `20` episodes lưu log/biểu đồ trong `temp/`, và gom báo cáo ngắn gọn toàn chuỗi 3 bước vào `docs/mdp/README.md`.
- **Constraints:**
  - Không phá vỡ `ConstantActionPolicy`, `AngleVelocityPolicy`, hay các script/artifacts cũ.
  - Không bịa số liệu — mọi số liệu của policy mới phải lấy từ lần chạy thực tế.
  - Tài liệu `docs/mdp/` phải ngắn gọn, súc tích theo đúng yêu cầu (mỗi bước làm gì + bảng so sánh + phân tích ngắn).
  - Không thêm dependency mới.
- **Acceptance Criteria:**
  - `LinearStatePolicy` tuân thủ `Policy` protocol, kiểm tra chính xác quy tắc dot-product `sum(w_i * s_i) > threshold` (mặc định với `CARTPOLE_FULL_STATE_WEIGHTS = (0.05, 0.1, 1.0, 1.0)` khớp đúng công thức).
  - Script `temp/mdp_full_state_rollout.py` chạy ổn định, lưu `transitions.csv`, `episode_summary.json`, `mdp_full_state_trajectories.png` vào `temp/outputs/mdp_full_state_rollout/`.
  - Toàn bộ Smoke Test & Normal Test (`test/test_mdp_rollout.py`) PASS.
  - `docs/mdp/README.md` ngắn gọn, đủ 3 bước + phân tích ngắn policy mới; xóa `docs/pipelines/experiment.md` cũ để tránh trùng lặp; kiểm tra toàn bộ link & số liệu khớp 100%.

---

## Assumptions

1. Đặt class tổng quát `LinearStatePolicy(weights=..., threshold=0.0, positive_action=1, non_positive_action=0)` kèm hằng `CARTPOLE_FULL_STATE_WEIGHTS = (0.05, 0.1, 1.0, 1.0)` trong `src/rl/policies.py` (export qua `src/rl/__init__.py`) để dễ tái sử dụng cho mọi bộ trọng số tuyến tính về sau.
2. Lưu toàn bộ tài liệu chuỗi thí nghiệm MDP ngắn gọn vào 1 file duy nhất `docs/mdp/README.md` (trình bày theo mạch: Bước 1 → Bước 2 → Bước 3 + bảng so sánh + phân tích ngắn) và dọn bỏ file trùng `docs/pipelines/experiment.md` (cùng thư mục rỗng `docs/pipelines/`).
3. Script chạy mới là `temp/mdp_full_state_rollout.py`, lưu artifacts vào `temp/outputs/mdp_full_state_rollout/`.

---

## Validation Checklist

- [x] Đã đọc Project Rules (`PROJECT_RULE.md`)
- [x] Rõ mục tiêu thí nghiệm & giả thuyết kiểm chứng
- [x] Rõ cấu trúc chuyển docs sang `docs/mdp/`
- [x] Kỹ sư duyệt `plan.md`
