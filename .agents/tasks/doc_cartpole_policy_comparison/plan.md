---
title: Plan — Document CartPole-v1 Policy Comparison Report
doc_type: Plan
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Plan: `doc_cartpole_policy_comparison`

## Objective

Tham chiếu: `.agents/tasks/doc_cartpole_policy_comparison/task.md`.

Tạo báo cáo ngắn gọn tổng hợp kết quả so sánh thực nghiệm giữa `ConstantActionPolicy(0)` và `AngleVelocityPolicy` trên `CartPole-v1` (`20` episodes, `seed=42..61`) kèm Error Analysis vào `docs/`.

---

## Understanding

- Kỹ sư muốn lưu kết quả so sánh thực nghiệm và phần Error Analysis vừa chạy vào `docs/` dưới dạng ngắn gọn, dễ tra cứu.
- Theo `PROJECT_RULE.md` và `MODEL_PIPELINE.md`, tài liệu tổng hợp thí nghiệm & so sánh runs đặt tại `docs/pipelines/experiment.md`.
- Nếu Kỹ sư muốn xếp thành bài ghi chú học tập tiếp theo (`docs/learning/05_cartpole_policy_comparison.md` + cập nhật index `docs/learning/README.md`), có thể đổi vị trí trước khi thực thi.

### Assumptions cần Kỹ sư xác nhận
1. **Đường dẫn lưu file đề xuất (Recommended):** `docs/pipelines/experiment.md` (khớp chuẩn `PROJECT_RULE.md` & `MODEL_PIPELINE.md`, thuận tiện nối tiếp bảng thí nghiệm khi thêm Q-Learning/DQN/PPO). *(Phương án khác: `docs/learning/05_cartpole_policy_comparison.md`.)*
2. Giữ văn phong thật ngắn gọn (4 mục: Thiết lập, Bảng so sánh, Error Analysis, Reproducibility & Artifacts).

---

## Scope

- **In Scope:**
  - Tạo file báo cáo tại `docs/pipelines/experiment.md`.
  - Kiểm tra đối chiếu số liệu, đường dẫn tương đối và cú pháp Markdown.
  - Ghi test/verification note & execution log ngắn gọn vào `.agents/tests/` và `.agents/logs/`.
- **Out of Scope:**
  - Không chỉnh sửa code trong `src/`, `temp/`, `test/`.
  - Không chỉnh sửa `docs/learning/*`, `docs/DEFINE.md`, `docs/DESIGN.md` (trừ khi Kỹ sư chọn phương án đặt vào `docs/learning/`).

---

## Work Breakdown

1. **Step 1 — Viết báo cáo ngắn gọn tại `docs/pipelines/experiment.md`**
   - Frontmatter YAML chuẩn theo convention của repo.
   - Bảng so sánh định lượng `ConstantActionPolicy(0)` vs `AngleVelocityPolicy` trên cùng `seed=42..61`.
   - Mục Error Analysis giải thích nguyên nhân `2/20` episode `terminated=True` (`|x| > 2.4` dù `θ ≈ 0°`).
   - Lệnh chạy tái lập & link tương đối tới script, log JSON/CSV và biểu đồ PNG.
2. **Step 2 — Kiểm chứng (Testing)**
   - **Smoke Test:** Kiểm tra file tồn tại, không lỗi Markdown/frontmatter, mọi link tương đối trỏ tới file có thật.
   - **Normal Test:** Đối chiếu từng con số trong báo cáo khớp 100% với `episode_summary.json` của 2 lần chạy.
3. **Step 3 — Logging**
   - Ghi nhận vào `.agents/tests/doc_cartpole_policy_comparison.md` và `.agents/logs/doc_cartpole_policy_comparison.md`.

---

## Risks

- Link tương đối trỏ tới `temp/outputs/...` có thể hỏng nếu sau này dọn thư mục `temp/`.
  - *Mitigation:* Ghi rõ lệnh CLI để tái sinh artifacts bất cứ lúc nào với `seed=42`.

---

## Validation

- Kiểm tra tồn tại của tất cả các file đích được link trong báo cáo.
- Đối chiếu số liệu trực tiếp từ 2 file `episode_summary.json`.

---

## Deliverables

- `docs/pipelines/experiment.md`
- `.agents/tests/doc_cartpole_policy_comparison.md`
- `.agents/logs/doc_cartpole_policy_comparison.md`

---

## Estimated Impact

- **Tạo mới:** `docs/pipelines/experiment.md`, `.agents/tests/doc_cartpole_policy_comparison.md`, `.agents/logs/doc_cartpole_policy_comparison.md`.
- **Không đụng tới:** Toàn bộ `src/`, `temp/`, `test/`, `labs/`, `docs/learning/*`.

---

## Approval Gate (Bắt buộc)

- **TRẠNG THÁI HIỆN TẠI: APPROVED** — Kỹ sư đã duyệt lưu tại `docs/pipelines/experiment.md`. Chuyển sang `EXECUTION.md`.
