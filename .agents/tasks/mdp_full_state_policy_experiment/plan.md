---
title: Plan — Full-State Linear Policy Experiment & Consolidate MDP Docs
doc_type: Plan
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Plan: `mdp_full_state_policy_experiment`

## Objective

Tham chiếu: `.agents/tasks/mdp_full_state_policy_experiment/task.md`.

1. Bổ sung `LinearStatePolicy` vào `src/rl/policies.py` cho công thức `a = 1 if (0.05*x + 0.1*x_dot + theta + theta_dot) > 0 else 0`.
2. Chạy thí nghiệm có kiểm soát `20` episodes (`seed=42..61`) trên `CartPole-v1` qua `temp/mdp_full_state_rollout.py`, lưu đầy đủ log CSV/JSON và biểu đồ PNG `(r, a, θ)`.
3. Gom báo cáo ngắn gọn toàn bộ 3 bước thực nghiệm vào `docs/mdp/README.md` (mỗi bước làm gì + bảng so sánh 3 policy + phân tích ngắn cho policy mới, kể cả kiểm tra độ trôi `max|x|`) và xóa bản trùng `docs/pipelines/experiment.md`.

---

## Understanding

- **Giả thuyết kỹ thuật:** Policy bước 2 (`theta + theta_dot > 0`) thất bại `2/20` episodes do trôi biên xe `|x| > 2.4`. Policy bước 3 bổ sung `0.05*x + 0.1*x_dot` tạo lực kéo xe ngược về tâm `x = 0`, kỳ vọng giảm/triệt tiêu lỗi trôi xe.
- **Thiết kế tái sử dụng trong `src/rl/policies.py`:**
  - `LinearStatePolicy(weights: tuple[float, ...], threshold: float = 0.0, positive_action: int = 1, non_positive_action: int = 0)`: tổng quát cho mọi vector trọng số, kiểm tra `state.ndim == 1` và `len(state) == len(weights)`.
  - Hằng `CARTPOLE_FULL_STATE_WEIGHTS: tuple[float, ...] = (0.05, 0.1, 1.0, 1.0)` (khớp thứ tự `[x, x_dot, theta, theta_dot]`).
- **Tổ chức tài liệu `docs/mdp/`:**
  - Gom vào 1 file súc tích `docs/mdp/README.md` trình bày tiến trình 3 bước (mỗi bước 1–2 dòng mục tiêu/cách làm) + bảng so sánh định lượng 3 policy + phân tích ngắn kết quả thực tế bước 3 (so sánh steps, terminated/truncated và `max|x|` từ `transitions.csv`) + lệnh tái lập & link artifacts.
  - Xóa `docs/pipelines/experiment.md` (và thư mục rỗng `docs/pipelines/`) để không tồn tại 2 bản trùng nhau.

### Assumptions cần Kỹ sư xác nhận
1. Dùng `LinearStatePolicy` tổng quát + `CARTPOLE_FULL_STATE_WEIGHTS = (0.05, 0.1, 1.0, 1.0)` trong `src/rl/policies.py` (không hardcode trọng số trong hàm).
2. Gom tài liệu vào duy nhất `docs/mdp/README.md` và xóa `docs/pipelines/experiment.md` cũ (tránh duplicate).
3. Giữ nguyên `temp/mdp_action0_rollout.py`, `temp/mdp_angle_velocity_rollout.py` và các output cũ; thêm `temp/mdp_full_state_rollout.py` xuất vào `temp/outputs/mdp_full_state_rollout/`.

---

## Scope

- **In Scope:**
  - Cập nhật `src/rl/policies.py` và `src/rl/__init__.py` (thêm `LinearStatePolicy`, `CARTPOLE_FULL_STATE_WEIGHTS`).
  - Tạo `temp/mdp_full_state_rollout.py` và chạy thí nghiệm `20` episodes (`seed=42..61`).
  - Mở rộng `test/test_mdp_rollout.py` kiểm thử `LinearStatePolicy` (biên `>`, `== 0`, `<`, shape guard, 20 episodes reproducibility, logging & PNG).
  - Tạo `docs/mdp/README.md` (ngắn gọn 3 bước + so sánh + phân tích ngắn) và xóa `docs/pipelines/experiment.md`.
  - Chạy Smoke Test → Normal Test → kiểm tra trực quan PNG & kiểm tra link/số liệu docs → ghi `.agents/tests/`, `.agents/logs/`, `.agents/knowledge_extraction/`.
- **Out of Scope:**
  - Không sửa `src/rl/{types,rollout,logger}.py`, `src/evaluation/visualization.py`, `src/objects.py`, `temp/mdp_action0_rollout.py`, `temp/mdp_angle_velocity_rollout.py`, `docs/learning/*`, `labs/*`, `pyproject.toml`.

---

## Work Breakdown

1. **Step 1 — Thêm `LinearStatePolicy` vào `src/rl/policies.py` & export qua `src/rl/__init__.py`**
   - Cài đặt `@dataclass(frozen=True) class LinearStatePolicy` + `CARTPOLE_FULL_STATE_WEIGHTS = (0.05, 0.1, 1.0, 1.0)`.
   - Guard kiểm tra `weights` không rỗng, `state` là vector 1D cùng số chiều với `weights`.
2. **Step 2 — Tạo `temp/mdp_full_state_rollout.py` & chạy thí nghiệm (`20` episodes, `seed=42..61`)**
   - Sử dụng `LinearStatePolicy(weights=CARTPOLE_FULL_STATE_WEIGHTS)` cùng `run_rollout`, `save_rollout_logs`, `plot_rollout_trajectories`.
   - Xuất artifacts vào `temp/outputs/mdp_full_state_rollout/` (`transitions.csv`, `episode_summary.json`, `mdp_full_state_trajectories.png`).
3. **Step 3 — Mở rộng & chạy Testing 2 tầng (`test/test_mdp_rollout.py`)**
   - **Smoke Test:** Verify import path + logic quyết định biên (`>`, `== 0`, `<`) và guards của `LinearStatePolicy`.
   - **Normal Test:** Chạy toàn bộ bộ test (cũ + mới), chạy thực tế `temp/mdp_full_state_rollout.py`, kiểm tra trực quan PNG và trích xuất thống kê thực tế (`steps`, `terminated/truncated`, `max|x|`, `max|θ|`).
4. **Step 4 — Gom báo cáo ngắn gọn vào `docs/mdp/README.md` & dọn `docs/pipelines/experiment.md`**
   - Viết `docs/mdp/README.md` ngắn gọn, súc tích: tóm tắt từng bước 1–2–3, bảng so sánh 3 policy trên cùng `seed=42..61`, phân tích ngắn kết quả thực tế của policy mới, lệnh tái lập & links.
   - Xóa `docs/pipelines/experiment.md` (và thư mục rỗng `docs/pipelines/`).
   - Kiểm tra tự động toàn bộ link tương đối và đối chiếu số liệu 100% với 3 file `episode_summary.json` / `transitions.csv`.
5. **Step 5 — Logging & Knowledge Extraction**
   - Lưu báo cáo test tại `.agents/tests/mdp_full_state_policy_experiment.md`.
   - Lưu execution log tại `.agents/logs/mdp_full_state_policy_experiment.md`.
   - Cập nhật tri thức đã xác minh tại `.agents/knowledge_extraction/`.

---

## Risks

1. **Xóa `docs/pipelines/experiment.md` làm gãy link nếu có file cũ trong `.agents/logs/` tham chiếu lịch sử:**
   - *Mitigation:* Log cũ trong `.agents/logs/` mang tính lịch sử nên giữ nguyên, chỉ ghi rõ việc di dời sang `docs/mdp/README.md` trong log của task mới; kiểm tra không có file nào trong `docs/` hay `README.md` bị hỏng link.
2. **Giả định trước kết quả thực nghiệm (vd giả sử chắc chắn đạt 20/20):**
   - *Mitigation:* Tuân thủ tuyệt đối *No fabricated numbers* — chạy thực tế ở Step 3 rồi mới điền số liệu thật vào `docs/mdp/README.md` ở Step 4.

---

## Validation

- **Smoke Test:** `LinearStatePolicy` unit tests (positive, negative, zero boundary, shape mismatch) PASS.
- **Normal Test:**
  - `python -m unittest discover -s test -p "test_mdp_rollout.py" -v` → toàn bộ test PASS.
  - `python temp/mdp_full_state_rollout.py` → exit code `0`, xuất đủ CSV, JSON, PNG hợp lệ (xác minh trực quan PNG).
  - Script kiểm chứng `docs/mdp/README.md`: 100% link tương đối tồn tại và 100% số liệu khớp dữ liệu chạy thật.

---

## Deliverables

- `src/rl/policies.py` & `src/rl/__init__.py`
- `temp/mdp_full_state_rollout.py`
- `temp/outputs/mdp_full_state_rollout/{transitions.csv, episode_summary.json, mdp_full_state_trajectories.png}`
- `test/test_mdp_rollout.py`
- `docs/mdp/README.md` (thay thế `docs/pipelines/experiment.md`)
- `.agents/tests/mdp_full_state_policy_experiment.md`, `.agents/logs/mdp_full_state_policy_experiment.md`, `.agents/knowledge_extraction/`

---

## Estimated Impact

- **Tạo mới:** `temp/mdp_full_state_rollout.py`, `temp/outputs/mdp_full_state_rollout/*`, `docs/mdp/README.md`, workflow records trong `.agents/`.
- **Chỉnh sửa:** `src/rl/policies.py`, `src/rl/__init__.py`, `test/test_mdp_rollout.py`.
- **Xóa (di dời sang `docs/mdp/`):** `docs/pipelines/experiment.md` (và thư mục rỗng `docs/pipelines/`).
- **Không đụng tới:** `src/rl/{types,rollout,logger}.py`, `src/evaluation/visualization.py`, `src/objects.py`, `temp/mdp_action0_rollout.py`, `temp/mdp_angle_velocity_rollout.py`, `docs/learning/*`, `labs/*`, `pyproject.toml`.

---

## Approval Gate (Bắt buộc)

- **TRẠNG THÁI HIỆN TẠI: APPROVED** — Kỹ sư đã duyệt Plan. Chuyển sang `EXECUTION.md`.
