---
title: Plan — MDP Action-0 Rollout, Logging & Visualization
doc_type: Plan
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Plan: `mdp_action0_rollout`

## Objective

Tham chiếu: `.agents/tasks/mdp_action0_rollout/task.md`.

Xây dựng bộ module RL tái sử dụng trong `src/` (rollout, logging, visualization) và script chạy thử trong `temp/mdp_action0_rollout.py` để:
1. Chạy `CartPole-v1` với chính sách cố định toàn `action = 0` qua nhiều episode (có kiểm soát `seed`).
2. In rõ từng bước `print(s, a, r, s2)` cùng góc `θ` và trạng thái `terminated`/`truncated` để thấy trực tiếp **Transition + Reward + Terminal**.
3. Lưu đầy đủ log các episode (transitions + episode summary) xuống file.
4. Vẽ và lưu biểu đồ trực quan hóa `r` (reward), `a` (action), và `θ` (pole angle) theo thời gian (`step`).

---

## Understanding

- **Tách ranh giới đúng `PROJECT_RULE.md`:**
  - `src/` chỉ chứa core logic tái sử dụng, chia theo Single Responsibility:
    - `src/rl/types.py`: Data contracts (`Transition`, `EpisodeRecord`, `RolloutConfig`, `Policy`, `ConstantActionPolicy`).
    - `src/rl/rollout.py`: Vòng lặp tương tác môi trường Gymnasium (`run_episode`, `run_rollout`), hỗ trợ callback theo bước (`on_step`) để caller linh hoạt in console hoặc thu thập thêm dữ liệu.
    - `src/rl/logger.py`: Ghi và đọc log chuẩn (`transitions.csv`, `episode_summary.json`).
    - `src/evaluation/visualization.py`: Trực quan hóa `r`, `a`, `θ` theo thời gian (`step`), hỗ trợ vẽ từ `list[EpisodeRecord]` hoặc đọc lại từ file CSV log.
  - `temp/mdp_action0_rollout.py`: Chỉ làm entrypoint gọn nhẹ (parse CLI config, gọi module trong `src/`, in console, lưu log + ảnh vào `temp/outputs/mdp_action0_rollout/`).
- **Vấn đề kỹ thuật phát hiện khi khảo sát môi trường:**
  - Trong virtualenv hiện tại, `src` đang là namespace package dùng chung với các editable project khác (`Deeplearning-UTH/src`, `fast_run/src`), còn `Mario_Reinforcement.egg-info/top_level.txt` đang trống.
  - Do đó, khi chạy trực tiếp `python temp/mdp_action0_rollout.py`, Python mặc định đưa `temp/` vào `sys.path[0]` chứ không đưa thư mục gốc repo.
  - **Giải pháp an toàn:** Không đụng vào cấu hình venv chung, giữ `src/` là namespace package (chỉ tạo `__init__.py` trong `src/rl/` và `src/evaluation/`), đồng thời thêm `REPO_ROOT` vào đầu `sys.path` ở entrypoint `temp/mdp_action0_rollout.py` (và trong file test) để luôn resolve đúng `Mario_Reinforcement_Learning/src`.

### Assumptions cần Kỹ sư xác nhận
1. Mặc định chạy `CartPole-v1`, `action=0`, `num_episodes=20`, `seed=42`, `render_mode=None` (đều đổi được qua tham số CLI).
2. Mặc định console in chi tiết `(s, a, r, s2)` của Episode 0 để dễ quan sát không bị trôi màn hình, và có cờ `--print-all` nếu muốn in toàn bộ các episode.
3. Log lưu gồm 2 file trong `temp/outputs/mdp_action0_rollout/`: `transitions.csv` (mỗi dòng 1 bước chuyển trạng thái) và `episode_summary.json` (config + tổng kết từng episode).
4. Biểu đồ `mdp_action0_trajectories.png` gồm 3 subplot chung trục X (`Step`):
   - Subplot 1: Reward `r_t` theo step (kèm chú thích tổng reward từng episode).
   - Subplot 2: Action `a_t` theo step (step plot rời rạc).
   - Subplot 3: Góc nghiêng gậy `θ_t` (độ `deg`, chú thích cả `rad`) theo step, kèm 2 đường ngưỡng đổ `±12°` (`±0.2095 rad`) và đánh dấu điểm `terminated=True`.
5. Đặt core mới trong `src/rl/` + `src/evaluation/`, giữ nguyên `src/objects.py` (đã được Kỹ sư chốt).

---

## Scope

- **In Scope:**
  - Tạo subpackage `src/rl/` (`__init__.py`, `types.py`, `rollout.py`, `logger.py`).
  - Tạo subpackage `src/evaluation/` (`__init__.py`, `visualization.py`).
  - Tạo script `temp/mdp_action0_rollout.py`.
  - Tạo unit/integration test `test/test_mdp_rollout.py` (dùng `unittest` chuẩn của Python, không cài thêm thư viện).
  - Chạy Smoke Test & Normal Test, xuất log & biểu đồ thật vào `temp/outputs/mdp_action0_rollout/`.
  - Hoàn thiện test evidence (`.agents/tests/`), execution log (`.agents/logs/`), và knowledge extraction (`.agents/knowledge_extraction/`).
- **Out of Scope:**
  - Huấn luyện thuật toán RL (Q-Learning, DQN, PPO, Value Iteration).
  - Chỉnh sửa `labs/`, `docs/`, `src/samples/`, `src/objects.py`, `temp/temp1.py`, `pyproject.toml`.
  - Cài đặt thêm thư viện ngoài.

---

## Work Breakdown

Mỗi bước thực thi độc lập kèm Self Audit theo `EXECUTION.md`:

1. **Step 1 — Xây dựng MDP Rollout Data Contracts & Runner (`src/rl/`)**
   - Tạo `src/rl/__init__.py`, `src/rl/types.py`, `src/rl/rollout.py`.
   - Cài đặt `Transition`, `EpisodeRecord`, `RolloutConfig`, `Policy` protocol, `ConstantActionPolicy`, `run_episode`, `run_rollout` (kiểm tra shape state, chuyển đổi `rad` ↔ `deg` rõ ràng, hỗ trợ `on_step` callback và seed từng episode `seed + episode_idx`).
2. **Step 2 — Xây dựng Rollout Logger (`src/rl/logger.py`)**
   - Cài đặt `save_rollout_logs(episodes, config, output_dir)` và `load_transitions_csv(csv_path)`.
   - Xuất `transitions.csv` (schema tường minh gồm state `s`, action `a`, reward `r`, next_state `s2`, `terminated`, `truncated`) và `episode_summary.json`.
3. **Step 3 — Xây dựng Trajectory Visualizer (`src/evaluation/visualization.py`)**
   - Tạo `src/evaluation/__init__.py`, `src/evaluation/visualization.py`.
   - Cài đặt `plot_rollout_trajectories(episodes, output_path, ...)` vẽ 3 subplot (`Reward r_t`, `Action a_t`, `Pole Angle θ_t`) theo `step`, kèm ngưỡng `±12°` (`±0.2095 rad`) cho CartPole và marker `terminated=True`, an toàn ở chế độ headless.
4. **Step 4 — Xây dựng Script chạy thử trong `temp/mdp_action0_rollout.py`**
   - Viết entrypoint CLI (`argparse`) sử dụng trực tiếp các module trong `src/rl` và `src/evaluation`.
   - In rõ từng bước `print(s, a, r, s2)` kèm `step`, `θ (rad/deg)` và `terminated/truncated`.
   - Lưu log và xuất biểu đồ vào `temp/outputs/mdp_action0_rollout/`.
5. **Step 5 — Viết bộ Test kiểm chứng (`test/test_mdp_rollout.py`) & Chạy Testing 2 tầng (`TESTING.md`)**
   - **Smoke Test:** Verify import path của `src.rl` & `src.evaluation` trỏ đúng vào repo hiện tại; chạy 1 episode `action=0` không lỗi runtime.
   - **Normal Test:** Chạy `test/test_mdp_rollout.py` (kiểm tra `terminated=True`, `θ` tăng dần, tái lập theo `seed`, round-trip CSV/JSON, tạo file PNG hợp lệ) và chạy thực tế `python temp/mdp_action0_rollout.py --episodes 20 --seed 42` để kiểm tra output console + artifacts.
6. **Step 6 — Logging & Knowledge Extraction (`LOGGING.md`, `KNOWLEDGE_EXTRACTION.md`)**
   - Lưu báo cáo test vào `.agents/tests/mdp_action0_rollout.md`.
   - Ghi execution log vào `.agents/logs/mdp_action0_rollout.md`.
   - Ghi nhận tri thức tái sử dụng (nếu có) vào `.agents/knowledge_extraction/`.

---

## Risks

1. **Namespace collision trên package `src`:** Do virtualenv cài editable nhiều repo cùng dùng tên `src`, nếu thiếu `REPO_ROOT` ở đầu `sys.path` có thể import nhầm `src/evaluation` từ repo khác.
   - *Mitigation:* Chèn `REPO_ROOT` vào `sys.path[0]` trong entrypoint `temp/` & file test, đồng thời thêm assertion kiểm tra đường dẫn module trong Smoke Test.
2. **Matplotlib GUI backend trên môi trường headless/terminal:** Gọi `plt.show()` khi không có display có thể gây lỗi hoặc treo lệnh.
   - *Mitigation:* Mặc định `show=False` và tự chọn backend non-interactive khi không yêu cầu hiển thị cửa sổ; chỉ gọi `plt.show()` khi người dùng truyền `--show` và backend không phải `agg`.
3. **CartPole state với `θ` ban đầu âm nhỏ:** Ở một số `seed`, góc ban đầu có thể là `-0.04 rad` nhưng vì liên tục đẩy trái (`action=0`), gia tốc góc luôn dương nên `θ` vẫn tăng dần qua `0` rồi vượt `+0.2095 rad` và `terminated=True` sau ~8–11 bước.

---

## Validation

- **Smoke Test:**
  - Verify `src.rl.__file__` và `src.evaluation.__file__` nằm trong `D:\notworLe\Desktop\gitvanhub\Mario_Reinforcement_Learning\src\`.
  - Chạy `run_episode` 1 lần với `ConstantActionPolicy(0)` thành công, `len(transitions) > 0`, `terminated == True`.
- **Normal Test:**
  - `python -m unittest discover -s test -p "test_mdp_rollout.py" -v` → toàn bộ test PASS.
  - `python temp/mdp_action0_rollout.py --episodes 20 --seed 42` → exit code `0`, console hiển thị rõ `(s, a, r, s2)` với `θ` tăng dần đến `terminated=True`.
  - Xác minh artifacts tồn tại và đúng nội dung:
    - `temp/outputs/mdp_action0_rollout/transitions.csv` (số dòng dữ liệu == tổng số step của 20 episodes).
    - `temp/outputs/mdp_action0_rollout/episode_summary.json` (đủ 20 episodes, hợp lệ JSON).
    - `temp/outputs/mdp_action0_rollout/mdp_action0_trajectories.png` (file PNG hợp lệ, mở đọc kiểm tra trực quan).
  - Xác minh reproducibility: chạy 2 lần cùng `--seed 42` cho ra kết quả giống nhau tuyệt đối.

---

## Deliverables

- **Code (`src/`):**
  - `src/rl/__init__.py`
  - `src/rl/types.py`
  - `src/rl/rollout.py`
  - `src/rl/logger.py`
  - `src/evaluation/__init__.py`
  - `src/evaluation/visualization.py`
- **Script (`temp/`):**
  - `temp/mdp_action0_rollout.py`
- **Tests (`test/`):**
  - `test/test_mdp_rollout.py`
- **Artifacts (`temp/outputs/mdp_action0_rollout/`):**
  - `transitions.csv`
  - `episode_summary.json`
  - `mdp_action0_trajectories.png`
- **Workflow Records (`.agents/`):**
  - `.agents/tests/mdp_action0_rollout.md`
  - `.agents/logs/mdp_action0_rollout.md`
  - `.agents/knowledge_extraction/` *(nếu có tri thức tái sử dụng được xác minh)*

---

## Estimated Impact

- **Module / file sẽ tạo mới:**
  - `src/rl/__init__.py`, `src/rl/types.py`, `src/rl/rollout.py`, `src/rl/logger.py`
  - `src/evaluation/__init__.py`, `src/evaluation/visualization.py`
  - `temp/mdp_action0_rollout.py`
  - `test/test_mdp_rollout.py`
  - `temp/outputs/mdp_action0_rollout/{transitions.csv, episode_summary.json, mdp_action0_trajectories.png}`
  - `.agents/tests/mdp_action0_rollout.md`, `.agents/logs/mdp_action0_rollout.md`
- **Module / file không đụng tới:**
  - `src/objects.py`, `src/samples/*`
  - `temp/temp1.py`
  - `labs/*`, `docs/*`, `notebooks/*`, `pyproject.toml`, `.agents/rules/*`

---

## Approval Gate (Bắt buộc)

- **TRẠNG THÁI HIỆN TẠI: APPROVED** — Kỹ sư đã xác nhận đặt core mới (`src/rl/`, `src/evaluation/`) và `num_episodes` mặc định = `20`. Chuyển sang `EXECUTION.md`.
