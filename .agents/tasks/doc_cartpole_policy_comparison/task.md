---
title: Document CartPole-v1 Policy Comparison Report
doc_type: Task
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Task: `doc_cartpole_policy_comparison`

## Task Metadata

- **Name:** `doc_cartpole_policy_comparison`
- **Status:** `Done`
- **Owner:** `notworLe`
- **Pipeline:** `MODEL_PIPELINE.md` *(Documentation / Experiment Summary)*
- **Version:** `0.1.0`
- **Priority:** `Low`

---

## Objective

Lưu báo cáo thực nghiệm ngắn gọn so sánh 2 policy trên `CartPole-v1` (`ConstantActionPolicy(0)` vs `AngleVelocityPolicy`, cùng bộ `20` episodes `seed=42..61`) kèm phần Error Analysis vào thư mục `docs/`.

---

## Inputs

- Kết quả thực nghiệm đã xác minh:
  - `temp/outputs/mdp_action0_rollout/episode_summary.json` & `mdp_action0_trajectories.png`
  - `temp/outputs/mdp_angle_velocity_rollout/episode_summary.json` & `mdp_angle_velocity_trajectories.png`
- Test reports & logs:
  - `.agents/tests/mdp_action0_rollout.md`
  - `.agents/tests/add_angle_velocity_policy.md`
  - `.agents/knowledge_extraction/angle_velocity_policy_analysis.md`

---

## Requirements

- Báo cáo **ngắn gọn, súc tích**, đúng số liệu thực tế (không bịa số liệu):
  1. Thiết lập thí nghiệm (`CartPole-v1`, `20` episodes, `seed=42..61`, lệnh tái lập).
  2. Bảng so sánh định lượng `ConstantActionPolicy(0)` vs `AngleVelocityPolicy` (`min/mean/max ± std`, `terminated`, `truncated`, `total_transitions`).
  3. Error Analysis ngắn gọn cho `2/20` episode `terminated=True` của `AngleVelocityPolicy` (trôi biên `|x| > 2.4` dù gậy thẳng quanh `0° ± 0.5°`: Ep 14 `x=+2.4045, θ=-0.10°`; Ep 18 `x=-2.4032, θ=+0.27°`).
  4. Liên kết tới script, log và biểu đồ liên quan.
- Tuân thủ frontmatter YAML và phong cách tài liệu hiện có trong `docs/`.

---

## Deliverables

- Tài liệu báo cáo tại `docs/pipelines/experiment.md` *(theo chuẩn `PROJECT_RULE.md` & `MODEL_PIPELINE.md`)* — hoặc đặt tại `docs/learning/05_cartpole_policy_comparison.md` nếu Kỹ sư muốn gom theo chuỗi bài học.

---

## Assumptions

1. Đặt file báo cáo tại `docs/pipelines/experiment.md` để đúng chuẩn cây thư mục `docs/pipelines/experiment.md` của `PROJECT_RULE.md` & `MODEL_PIPELINE.md` (dễ bổ sung thêm các thí nghiệm DQN/PPO sau này).
2. Chỉ tham chiếu tương đối tới artifacts trong `temp/outputs/` và script trong `temp/`, không copy file ảnh sang nơi khác nếu chưa yêu cầu.
3. Không sửa các file code trong `src/`, `temp/`, `test/` hay các file học tập cũ trong `docs/learning/`.

---

## Validation Checklist

- [x] Đã kiểm tra chuẩn `PROJECT_RULE.md` & `MODEL_PIPELINE.md`
- [x] Số liệu trích xuất 100% từ kết quả chạy thực tế đã xác minh
- [x] Kỹ sư xác nhận vị trí lưu file trong `docs/` và duyệt `plan.md`
