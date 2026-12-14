---
title: MDP Action-0 Rollout, Logging & Visualization
doc_type: Task
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Task: `mdp_action0_rollout`

## Task Metadata

- **Name:** `mdp_action0_rollout`
- **Status:** `Done`
- **Owner:** `notworLe`
- **Pipeline:** `MODEL_PIPELINE.md` *(áp dụng rút gọn cho RL exploration / rollout)*
- **Version:** `0.1.0`
- **Priority:** `Medium`

---

## Objective

Xây dựng các module tái sử dụng trong `src/` cho việc chạy rollout MDP, ghi log transitions/episodes, và trực quan hóa chuỗi `(r, a, θ)` theo thời gian; đồng thời tạo script thực thi trong `temp/` để chạy `CartPole-v1` với chính sách cố định toàn `action = 0`, in trực tiếp các bước `(s, a, r, s2)` nhằm quan sát rõ bộ ba **Transition + Reward + Terminal** (`θ` tăng dần và `terminated=True` sau ~10 bước).

---

## Background

Giai đoạn học nền tảng MDP cho dự án `Mario_Reinforcement_Learning`. Thay vì chỉ đọc công thức $(S, A, P, R, \gamma)$, cần quan sát trực tiếp quá trình chuyển trạng thái, nhận thưởng và kết thúc episode qua dữ liệu thực tế từ `CartPole-v1`, đồng thời tách sẵn logic rollout/logging/visualization vào `src/` để tái sử dụng cho các bài RL tiếp theo.

---

## Inputs

- **Environment:** `CartPole-v1` (Gymnasium `1.4.0`), state liên tục 4 chiều `[x, v, theta, omega]`, action rời rạc `{0: Left, 1: Right}`.
- **Policy mục tiêu:** Chính sách cố định `action = 0` ở mọi bước.
- **Dependencies sẵn có:** `gymnasium>=1.0`, `numpy`, `matplotlib` (đã có trong môi trường Python hiện tại).
- **Source code / Documents liên quan:**
  - `pyproject.toml`
  - `src/` (thư mục chứa code tái sử dụng)
  - `temp/` (thư mục chứa script chạy thử và artifact đầu ra)
  - `.agents/rules/dl-rule/`

---

## Business Requirement

Tạo công cụ chạy thử và quan sát trực quan cơ chế MDP trên `CartPole-v1` phục vụ học tập và xây dựng nền móng code tái sử dụng (rollout + logging + visualization) trong `src/` cho các thí nghiệm RL về sau.

---

## Problem Definition

- **Task:** RL Environment Rollout, Transition Logging & Trajectory Visualization (không có huấn luyện tham số mô hình; áp dụng chính sách cố định `a = 0`).
- **Input:** Cấu hình rollout (`env_id`, `action`, `num_episodes`, `seed`, `output_dir`).
- **Output:**
  1. Console log in rõ từng bước `(s, a, r, s2)` kèm `θ` và trạng thái `terminated/truncated`.
  2. File log lưu toàn bộ transitions (`transitions.csv`) và thống kê từng episode (`episode_summary.json`).
  3. Biểu đồ PNG trực quan hóa `r` (reward), `a` (action) và `θ` (pole angle) theo thời gian (`step`).
- **Target:** Quan sát rõ quy luật `θ` tăng dần và `terminated=True` sau khoảng ~8–12 bước khi giữ `action = 0` trong nhiều episode có kiểm soát `seed`.
- **Scope:** Core reusable modules trong `src/`, script thực thi + outputs trong `temp/`, kiểm thử trong `test/`.
- **Constraints:**
  - Không thêm dependency mới.
  - Không chỉnh sửa `labs/`, `docs/`, `src/samples/`, `src/objects.py`, `temp/temp1.py`.
  - Tái lập được kết quả qua `seed` cố định; không hardcode tham số hay đường dẫn.
- **Evaluation Metric:** N/A (không phải bài toán supervised training; đánh giá theo tính đúng đắn của transition logging, reproducibility và chất lượng biểu đồ).
- **Acceptance Criteria:**
  - Core logic (types, rollout runner, logger, visualizer) nằm tách bạch theo Single Responsibility trong `src/`.
  - Script trong `temp/` import và tái sử dụng trực tiếp từ `src/`.
  - Chạy được từ terminal mà không lỗi namespace package; in đúng `(s, a, r, s2)` cho thấy `θ` tăng dần tới `terminated=True`.
  - Lưu đầy đủ log nhiều episodes (CSV + JSON) và xuất biểu đồ PNG gồm 3 đại lượng `r`, `a`, `θ` theo `step`.
  - Smoke Test và Normal Test đều PASS.

---

## Requirements

### Documentation
- Docstring rõ ràng cho các class/hàm public trong `src/`; mô tả ngắn cấu trúc trong `plan.md` và ghi nhận kết quả trong `.agents/logs/`.

### Implementation
- **Reusable core (`src/`):**
  - Định nghĩa cấu trúc dữ liệu `Transition`, `EpisodeRecord`, `RolloutConfig`, `Policy` / `ConstantActionPolicy`.
  - Runner chạy 1 episode / nhiều episodes có callback theo bước và cố định `seed`.
  - Logger xuất/đọc transitions (CSV) và episode summaries (JSON).
  - Visualizer vẽ `r`, `a`, `θ` theo thời gian (`step`), kèm ngưỡng biên góc `±12°` (`±0.2095 rad`) và điểm `terminated`.
- **Runnable script (`temp/`):**
  - `temp/mdp_action0_rollout.py` nhận cấu hình qua CLI (`argparse`), in `(s, a, r, s2)`, lưu log và xuất biểu đồ vào `temp/outputs/mdp_action0_rollout/`.

### Experiment
- Chạy mặc định `20` episodes trên `CartPole-v1` với `action = 0`, `seed = 42` (cấu hình được qua CLI).

### Visualization
- Biểu đồ 3 subplots đồng bộ trục `step`:
  1. Reward `r_t` theo thời gian.
  2. Action `a_t` theo thời gian.
  3. Góc nghiêng gậy `θ_t` (rad & độ) theo thời gian kèm ngưỡng đổ `±12°` và marker `terminated=True`.

### Analysis
- N/A (chỉ quan sát trực tiếp quy luật vật lý MDP và thống kê số bước trụ / góc kết thúc giữa các episode).

---

## Deliverables

- **Source (`src/`):** `src/rl/types.py`, `src/rl/rollout.py`, `src/rl/logger.py`, `src/evaluation/visualization.py` (kèm `__init__.py` nội bộ của từng subpackage).
- **Script (`temp/`):** `temp/mdp_action0_rollout.py`.
- **Tests (`test/`):** `test/test_mdp_rollout.py` + báo cáo test tại `.agents/tests/`.
- **Artifacts (`temp/outputs/mdp_action0_rollout/`):** `transitions.csv`, `episode_summary.json`, `mdp_action0_trajectories.png`.
- **Workflow logs:** `.agents/logs/` & `.agents/knowledge_extraction/`.

---

## Constraints

- **Training ownership:** Đây là rollout ngắn vài episode (không phải full training); Agent chỉ chạy xác minh ngắn theo `TESTING.md`.
- **No fabricated numbers:** Mọi số liệu in ra hoặc báo cáo phải lấy từ lần chạy thực tế.
- **Repository boundaries:** Không sửa các file/module ngoài phạm vi đã liệt kê.

---

## References

- `.agents/rules/dl-rule/PROJECT_RULE.md`
- `.agents/rules/dl-rule/MODEL_PIPELINE.md`
- `.agents/rules/dl-rule/TESTING.md`
- `README.md`

---

## Assumptions

1. Môi trường mặc định là `CartPole-v1`, chế độ headless (`render_mode=None`), số episode mặc định `num_episodes=20`, `seed=42` (có thể đổi qua CLI args).
2. Không tạo `src/__init__.py` ở gốc `src/` để giữ tương thích namespace package `src` hiện đang dùng chung giữa nhiều editable packages trong virtualenv; thay vào đó script trong `temp/` tự thêm `REPO_ROOT` vào đầu `sys.path` để luôn trỏ đúng `Mario_Reinforcement_Learning/src`.
3. Biểu đồ lưu tự động ra PNG (không bật popup chặn terminal trừ khi truyền `--show`).
4. Toàn bộ file log và biểu đồ đầu ra được lưu trong `temp/outputs/mdp_action0_rollout/` để giữ gọn thư mục `temp/`.

---

## Validation Checklist

- [x] Đã đọc Project Rules (`PROJECT_RULE.md`)
- [x] Đã hiểu Objective và Business Requirement
- [x] Inputs đầy đủ
- [x] Acceptance Criteria và Constraints rõ ràng
- [x] Kỹ sư xác nhận các Assumptions và duyệt `plan.md` (core mới ở `src/rl/` & `src/evaluation/`, mặc định `20` episodes)
