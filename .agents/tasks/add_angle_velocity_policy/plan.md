---
title: Plan — Add Angle + Angular Velocity Heuristic Policy
doc_type: Plan
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Plan: `add_angle_velocity_policy`

## Objective

Tham chiếu: `.agents/tasks/add_angle_velocity_policy/task.md`.

Thêm policy tái sử dụng `AngleVelocityPolicy` (`a = 1 if (theta + theta_dot) > 0 else 0`) vào `src/rl/`, đảm bảo trực quan hóa đẹp cả với episode ngắn lẫn episode dài (`truncated=True`), và tạo script chạy thử `temp/mdp_angle_velocity_rollout.py` (mặc định `20` episodes, `seed=42`) để in `(s, a, r, s2)`, lưu log CSV/JSON và vẽ biểu đồ `(r, a, θ)`.

---

## Understanding

- Policy yêu cầu là bộ điều khiển phản hồi tuyến tính theo góc và vận tốc góc của gậy trên `CartPole-v1`:
  $$a_t = \begin{cases} 1 & \text{nếu } \theta_t + \dot{\theta}_t > 0 \\ 0 & \text{ngược lại} \end{cases}$$
- Khác với `ConstantActionPolicy(0)` (đổ sau 8–10 bước), policy này chủ động đẩy ngược hướng đổ của gậy nên episode có thể kéo dài hàng trăm bước hoặc đạt giới hạn `500` bước (`truncated=True`).
- Vì vậy cần 2 điểm kỹ thuật đi kèm để hệ thống chạy ổn định:
  1. **Visualization (`src/evaluation/visualization.py`):** Bổ sung marker riêng cho `truncated=True` (khác với đỏ `X` của `terminated=True`) và ẩn marker chấm tròn dày đặc trên từng bước khi episode dài (`> 30` bước) để đường đồ thị `r`, `a`, `θ` không bị bết nét.
  2. **Console output (`temp/mdp_angle_velocity_rollout.py`):** Thêm tùy chọn `--max-print-steps` (mặc định `20`, đặt `0` để in toàn bộ) để terminal gọn gàng trong khi `transitions.csv` vẫn ghi đầy đủ 100% các bước.

### Assumptions cần Kỹ sư xác nhận
1. Đặt policy mới `AngleVelocityPolicy` trong module chuyên trách `src/rl/policies.py` (export ở `src/rl/__init__.py`, giữ nguyên `ConstantActionPolicy` trong `src/rl/types.py` và re-export tại `src/rl/policies.py` để không breaking change).
2. Giữ nguyên `temp/mdp_action0_rollout.py` + `temp/outputs/mdp_action0_rollout/`; tạo script mới `temp/mdp_angle_velocity_rollout.py` (mặc định `20` episodes, `seed=42`, lưu vào `temp/outputs/mdp_angle_velocity_rollout/`).
3. Cho phép cấu hình linh hoạt tham số policy (`theta_index=2`, `theta_dot_index=3`, `theta_weight=1.0`, `theta_dot_weight=1.0`, `threshold=0.0`) với giá trị mặc định khớp chính xác `a = 1 if (theta + theta_dot) > 0 else 0`.

---

## Scope

- **In Scope:**
  - Tạo `src/rl/policies.py` với `AngleVelocityPolicy` (kèm kiểm tra kích thước state vector) và re-export `ConstantActionPolicy`.
  - Cập nhật `src/rl/__init__.py` để export `AngleVelocityPolicy`.
  - Tinh chỉnh `src/evaluation/visualization.py`: hỗ trợ marker `truncated=True` và tự động ẩn dot marker dày đặc khi `num_steps > 30`.
  - Tạo `temp/mdp_angle_velocity_rollout.py`.
  - Mở rộng `test/test_mdp_rollout.py` với unit test & integration test cho `AngleVelocityPolicy` và visualization episode dài.
  - Chạy Smoke Test → Normal Test → kiểm tra trực quan ảnh PNG → ghi `.agents/tests/`, `.agents/logs/`, `.agents/knowledge_extraction/`.
- **Out of Scope:**
  - Sửa `temp/mdp_action0_rollout.py` hoặc ghi đè `temp/outputs/mdp_action0_rollout/`.
  - Sửa `src/objects.py`, `src/samples/*`, `labs/*`, `docs/*`, `pyproject.toml`.
  - Thêm thuật toán học RL (Q-learning/DQN/PPO) hoặc dependency mới.

---

## Work Breakdown

1. **Step 1 — Cài đặt `AngleVelocityPolicy` trong `src/rl/policies.py` & export qua `src/rl/__init__.py`**
   - Cài đặt `@dataclass(frozen=True) class AngleVelocityPolicy` tuân thủ `Policy` protocol.
   - Kiểm tra hợp lệ `theta_index`, `theta_dot_index` và kiểm tra shape 1D / đủ chiều khi `select_action(state)` được gọi.
   - Re-export tại `src/rl/__init__.py`.
2. **Step 2 — Tinh chỉnh `src/evaluation/visualization.py` cho episode dài & `truncated=True`**
   - Bổ sung marker phân biệt `truncated=True` (màu tím/xanh vuông hoặc tam giác) bên cạnh `terminated=True` (đỏ `X`).
   - Chỉ vẽ marker chấm từng bước trên đường `r`, `a`, `θ` khi episode ngắn (`<= 30` bước), tránh bết nét khi episode dài tới 500 bước.
   - Giữ tương thích ngược 100% với hàm `plot_rollout_trajectories` và `plot_trajectories_from_csv`.
3. **Step 3 — Tạo script chạy thử `temp/mdp_angle_velocity_rollout.py`**
   - CLI tương tự `temp/mdp_action0_rollout.py` (`--env-id`, `--episodes 20`, `--seed 42`, `--print-episode 0`, `--max-print-steps 20`, `--print-all`, `--output-dir`, `--show`).
   - Sử dụng `AngleVelocityPolicy()` + `run_rollout` + `save_rollout_logs` + `plot_rollout_trajectories`.
   - Lưu log & biểu đồ tại `temp/outputs/mdp_angle_velocity_rollout/`.
4. **Step 4 — Mở rộng kiểm thử (`test/test_mdp_rollout.py`) & Chạy Testing 2 tầng (`TESTING.md`)**
   - **Smoke Test:** Verify `AngleVelocityPolicy` trả đúng `1` khi `theta + theta_dot > 0`, `0` khi `<= 0` (kể cả biên `0.0`), và chạy 1 episode `CartPole-v1` thành công.
   - **Normal Test:** Chạy toàn bộ bộ test (bao gồm regression tests cũ của `ConstantActionPolicy`, reproducibility 20 episodes, logging CSV/JSON, vẽ PNG cho `AngleVelocityPolicy`), chạy thực tế `python temp/mdp_angle_velocity_rollout.py` và kiểm tra trực quan PNG.
5. **Step 5 — Logging & Knowledge Extraction**
   - Ghi báo cáo test vào `.agents/tests/add_angle_velocity_policy.md`.
   - Ghi execution log vào `.agents/logs/add_angle_velocity_policy.md`.
   - Cập nhật tri thức mới (nếu có) tại `.agents/knowledge_extraction/`.

---

## Risks

1. **Episode dài (lên tới 500 bước) làm loãng/bết biểu đồ `a_t` (chuyển liên tục 0↔1) hoặc quá nhiều dòng in terminal:**
   - *Mitigation:* Ẩn chấm điểm rời rạc khi `num_steps > 30` trong `visualization.py`, dùng `--max-print-steps 20` mặc định ở CLI, và kiểm tra trực quan file PNG thực tế trong pha Testing.
2. **Breaking change tới code/test của task `mdp_action0_rollout`:**
   - *Mitigation:* Giữ nguyên `ConstantActionPolicy` trong `src/rl/types.py` và chạy lại toàn bộ regression tests trong `test/test_mdp_rollout.py`.

---

## Validation

- **Smoke Test:**
  - Unit tests cho `AngleVelocityPolicy` tại các giá trị dương, âm, đúng biên `0.0`, và state thiếu chiều (raise `ValueError`).
  - Chạy 1 episode `CartPole-v1` với `AngleVelocityPolicy()`.
- **Normal Test:**
  - `python -m unittest discover -s test -p "test_mdp_rollout.py" -v` → toàn bộ test cũ + mới đều PASS.
  - `python temp/mdp_angle_velocity_rollout.py` → exit code `0`, sinh đầy đủ `transitions.csv`, `episode_summary.json`, `mdp_angle_velocity_trajectories.png` (mở kiểm tra trực quan).
  - Xác minh regression: chạy lại `python temp/mdp_action0_rollout.py` vẫn cho kết quả y hệt (`190` transitions, `mean=9.50` steps).

---

## Deliverables

- `src/rl/policies.py`
- `src/rl/__init__.py` (cập nhật export)
- `src/evaluation/visualization.py` (tinh chỉnh hiển thị episode dài & `truncated=True`)
- `temp/mdp_angle_velocity_rollout.py`
- `temp/outputs/mdp_angle_velocity_rollout/{transitions.csv, episode_summary.json, mdp_angle_velocity_trajectories.png}`
- `test/test_mdp_rollout.py` (bổ sung test cases)
- `.agents/tests/add_angle_velocity_policy.md`, `.agents/logs/add_angle_velocity_policy.md`

---

## Estimated Impact

- **Tạo mới:** `src/rl/policies.py`, `temp/mdp_angle_velocity_rollout.py`, artifacts trong `temp/outputs/mdp_angle_velocity_rollout/`, workflow records trong `.agents/`.
- **Chỉnh sửa:** `src/rl/__init__.py`, `src/evaluation/visualization.py`, `test/test_mdp_rollout.py`.
- **Không đụng tới:** `src/rl/types.py`, `src/rl/rollout.py`, `src/rl/logger.py`, `temp/mdp_action0_rollout.py`, `temp/outputs/mdp_action0_rollout/*`, `src/objects.py`, `labs/*`, `docs/*`, `pyproject.toml`.

---

## Approval Gate (Bắt buộc)

- **TRẠNG THÁI HIỆN TẠI: APPROVED** — Kỹ sư đã duyệt Plan. Chuyển sang `EXECUTION.md`.
