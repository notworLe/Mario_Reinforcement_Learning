---
title: Plan — Discretization & Data-vs-Compute Trade-off Experiment
doc_type: Plan
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Plan: `mdp_discretization_tradeoff`

## Objective

Tham chiếu: `.agents/tasks/mdp_discretization_tradeoff/task.md`.

Xây dựng pipeline rời rạc hóa + Model-Based MDP (sparse `P[a]`, `R[a]`) + Value Iteration + đánh giá trên `CartPole-v1` thật, chạy thí nghiệm so sánh **Fixed (`500k` samples)** vs **Proportional (`50 × NB⁴` samples)** trên `NB ∈ {4, 6, 8, 10, 14, 18}`, xuất 2 biểu đồ (`Return vs NB`, `VI Time vs NB` trục y log) và viết báo cáo giải thích ngắn gọn tại `knowledge/mdp/docs/discretization_tradeoff.md`.

---

## Understanding

- **Bài toán kỹ thuật cốt lõi:**
  1. **Rời rạc hóa (`StateDiscretizer`):** Ánh xạ vector 4D `[x, v, theta, omega]` về bộ 4 chỉ số bin 0-indexed `(i0, i1, i2, i3)` rồi nén mixed-radix (`ravel_multi_index` / vector stride) sang `state_id ∈ [0, NB⁴ - 1]`, cộng thêm trạng thái hấp thụ `TERM = NB⁴` (`S = NB⁴ + 1`).
  2. **Lấy mẫu & xây model thưa (`SparseMDP`):**
     - Lấy `n_samples` transitions `(s, a, r, s', terminated)` với `s ~ Uniform(bounds)`, `a ~ Uniform({0, 1})` bước qua động lực học Euler chính xác của `CartPole-v1` (vectorized NumPy, kiểm chứng parity `< 1e-6` với `gym.make("CartPole-v1").step` trong unit test).
     - Xây `P[a]` dạng `scipy.sparse.csr_matrix` kích thước `(S, S)` và `R[a]` kích thước `(S,)`. Đo bộ nhớ bằng `sum(P[a].nnz)` và độ phủ `Coverage = % (s, a)` trong `2 * NB⁴` có `≥ 1` mẫu.
  3. **Value Iteration:** Chạy `Q[a] = R[a] + gamma * (P[a] @ V)` (`gamma = 0.99`, `tol = 1e-4`, `max_iter = 1000`), đo thời gian bằng `time.perf_counter()`. Trích policy tham lam $\pi(s) = \arg\max_a Q(s, a)$ bọc vào `TabularPolicy` tuân thủ `Policy` protocol hiện có.
  4. **Đánh giá thực tế:** Chạy `100` episodes trên môi trường `gym.make("CartPole-v1")` thật với bộ `100` seeds cố định giống nhau (`10_000..10_099`) cho mọi cấu hình → ghi `mean_return`, `std_return`, `% đạt 500`.
  5. **So sánh 2 chế độ & trực quan hóa:**
     - **Fixed:** `n_samples = 500_000` cho `NB ∈ {4, 6, 8, 10, 14, 18}`.
     - **Proportional:** `n_samples = 50 * NB**4` (`12.8k, 64.8k, 204.8k, 500k, 1.92M, 5.25M`).
     - Biểu đồ 2 khung cạnh nhau: (1) `Mean Return vs NB` so sánh 2 đường (kèm chú thích điểm khuỷu tay & ngưỡng `500`), (2) `VI Time (s) vs NB` trục y log (`semilogy`).

### Assumptions cần Kỹ sư xác nhận
1. **Phân bố lấy mẫu:** Dùng **Uniform state sampling trên `bounds`** (thay vì random rollout từ `env.reset()`) để đo đúng độ phủ toàn lưới và so sánh trực diện mật độ mẫu `25 / (s, a)` của chế độ `50 × NB⁴` với chế độ cố định `500k`. *(Nếu bạn muốn chạy bằng random rollout từ `env.reset()` thay vì uniform box sampling, báo mình đổi trước khi code).*
2. **Tốc độ lấy mẫu 5.25M transitions:** Dùng động lực học `CartPole-v1` vectorized bằng NumPy (đã có unit test kiểm chứng khớp tuyệt đối với `gym.make("CartPole-v1").step` sai số `< 1e-6`), còn toàn bộ bước đánh giá `100` episodes chạy 100% trên `gym.make("CartPole-v1")` thật.
3. **Vị trí docs & cập nhật README:** Lưu báo cáo ngắn gọn tại `knowledge/mdp/docs/discretization_tradeoff.md` và bổ sung 1 dòng dẫn link trong `knowledge/mdp/README.md`.

---

## Scope

- **In Scope:**
  - Tạo `src/rl/discretizer.py` (`StateDiscretizer`, `CARTPOLE_DEFAULT_BOUNDS`).
  - Tạo `src/rl/tabular_mdp.py` (`step_cartpole_batch`, `sample_cartpole_transitions`, `SparseMDP`, `build_sparse_mdp`, `ValueIterationResult`, `value_iteration`, `TabularPolicy`, `evaluate_policy`).
  - Cập nhật `src/rl/__init__.py` export các lớp/hàm mới.
  - Cập nhật `src/evaluation/visualization.py` thêm `plot_discretization_tradeoff(...)`.
  - Tạo script thí nghiệm `knowledge/mdp/mdp_discretization_tradeoff.py`.
  - Tạo bộ test `test/test_discretization_mdp.py` (parity vật lý với Gym thật, kiểm tra ví dụ `(2,5,2,1) -> 2521` & `x=0.4 -> bin 5`, sparse `P` tổng hàng = 1, VI hội tụ, smoke pipeline).
  - Chạy Smoke Test → Normal Test → chạy thí nghiệm thật 2 chế độ (`NB ∈ {4, 6, 8, 10, 14, 18}`) → kiểm tra trực quan PNG.
  - Viết báo cáo ngắn gọn tại `knowledge/mdp/docs/discretization_tradeoff.md` + cập nhật `knowledge/mdp/README.md`.
  - Ghi test report, execution log, knowledge extraction tại `.agents/`.
- **Out of Scope:**
  - Không sửa `src/rl/{types,policies,rollout,logger}.py`, 3 script rollout cũ trong `knowledge/mdp/`, `labs/lab1/*`, `docs/learning/*`, `pyproject.toml`.
  - Không cài thêm thư viện mới (dùng `scipy` sẵn có).

---

## Work Breakdown

1. **Step 1 — Xây dựng `StateDiscretizer` (`src/rl/discretizer.py`)**
   - Hỗ trợ `encode`, `encode_tuple`, `encode_batch` (vectorized), `decode` (`ravel_multi_index` / `unravel_index`), `edges`, `n_states`, `terminal_state`.
   - Khớp chính xác quy ước 0-indexed (`x=0.4` trong `[-2.4, 2.4]` với `NB=10` → bin `5`; `(2, 5, 2, 1)` → `2521`).
2. **Step 2 — Xây dựng Vectorized CartPole Sampler, Sparse MDP & Value Iteration (`src/rl/tabular_mdp.py` + `src/rl/__init__.py`)**
   - Cài đặt `step_cartpole_batch` khớp phương trình Euler trong `CartPoleEnv.step` và `sample_cartpole_transitions`.
   - Cài đặt `build_sparse_mdp` (dùng `scipy.sparse.csr_matrix` để tính `nnz` chính xác & nhân ma trận nhanh).
   - Cài đặt `value_iteration` (đo `perf_counter`), `TabularPolicy` (tuân thủ `Policy`), và `evaluate_policy` trên `gym.make("CartPole-v1")` thật.
3. **Step 3 — Thêm hàm vẽ trade-off vào `src/evaluation/visualization.py`**
   - Cài đặt `plot_discretization_tradeoff` vẽ 2 đồ thị: `Mean Return vs NB` (so sánh 2 đường Fixed vs Proportional, hiển thị `% đạt 500` & ngưỡng `500`) và `VI Time (s) vs NB` (trục y log, so sánh 2 đường).
4. **Step 4 — Tạo script thí nghiệm `knowledge/mdp/mdp_discretization_tradeoff.py` & bộ test `test/test_discretization_mdp.py`**
   - Viết script CLI (`REPO_ROOT` tìm theo `pyproject.toml`, output mặc định `knowledge/mdp/outputs/mdp_discretization_tradeoff/`).
   - Viết unit/parity tests trong `test/test_discretization_mdp.py`.
5. **Step 5 — Chạy Testing 2 tầng (`TESTING.md`) & Chạy thí nghiệm thật 2 chế độ**
   - **Smoke Test:** Chạy unit tests (`discretizer`, physics parity `< 1e-6` với Gym thật, `build_sparse_mdp`, `value_iteration`, smoke pipeline `NB=4`).
   - **Normal Test:** Chạy toàn bộ test repo (`test_mdp_rollout.py` + `test_discretization_mdp.py`), chạy thí nghiệm đầy đủ `NB ∈ {4, 6, 8, 10, 14, 18}` cho cả 2 chế độ (`500k` vs `50 × NB⁴`), kiểm tra trực quan `discretization_tradeoff.png`.
6. **Step 6 — Viết báo cáo ngắn gọn `knowledge/mdp/docs/discretization_tradeoff.md` & cập nhật `knowledge/mdp/README.md`**
   - Trình bày súc tích: bảng kết quả thực nghiệm 2 chế độ, phân tích 2 đường return (điểm khuỷu tay & chứng minh bottleneck dữ liệu), link tới biểu đồ & CSV/JSON.
   - Kiểm chứng tự động 100% link và đối chiếu số liệu khớp JSON/CSV.
7. **Step 7 — Logging & Knowledge Extraction**
   - Ghi `.agents/tests/mdp_discretization_tradeoff.md`, `.agents/logs/mdp_discretization_tradeoff.md`, `.agents/knowledge_extraction/`.

---

## Risks

1. **Đỉnh `NB = 18` ở chế độ Proportional (`5,248,800` samples, `104,977` states) có thể tốn RAM/thời gian khi gom `coo_matrix` hoặc chạy VI:**
   - *Mitigation:* Dùng `int32`/`float32` hoặc chunking hợp lý khi tạo mảng chuyển trạng thái và `csr_matrix.sum_duplicates()` (O(N log k)), chỉ tạo ma trận thưa thay vì bảng dense; kiểm chứng thời gian thực tế ngay trong bước chạy.
2. **Sai lệch nhỏ giữa hàm vật lý vectorized và `gym.make("CartPole-v1")`:**
   - *Mitigation:* Viết test parity trực tiếp trên `1,000` cặp `(state, action)` ngẫu nhiên đối chiếu với `CartPoleEnv.step` (`max_abs_diff < 1e-6`, `terminated` khớp `1000/1000`).
3. **Vận tốc `v` hoặc `omega` khi đánh giá thật vượt ra ngoài `[-3.0, 3.0]`:**
   - *Mitigation:* `np.digitize` với `nb - 1` vạch chia nội bộ tự động kẹp mọi giá trị nhỏ hơn `lo` vào bin `0` và lớn hơn `hi` vào bin `nb - 1`, đảm bảo không bao giờ lỗi out-of-bounds.

---

## Validation

- **Smoke Test:** `test_discretization_mdp.py` unit tests (mapping ví dụ `x=0.4 -> 5`, `(2,5,2,1) -> 2521`, physics parity vs Gym thật, tổng xác suất mỗi hàng đã thăm = `1.0`, VI hội tụ) PASS.
- **Normal Test:**
  - `python -m unittest discover -s test -p "test_*.py" -v` → toàn bộ test cũ (`10`) + mới PASS.
  - `python knowledge/mdp/mdp_discretization_tradeoff.py` → exit code `0`, xuất đủ `tradeoff_results.csv`, `tradeoff_summary.json`, `discretization_tradeoff.png` (mở kiểm tra trực quan).
  - Kiểm chứng tự động toàn bộ link và số liệu trong `knowledge/mdp/docs/discretization_tradeoff.md`.

---

## Deliverables

- **Core (`src/`):** `src/rl/discretizer.py`, `src/rl/tabular_mdp.py`, cập nhật `src/rl/__init__.py`, cập nhật `src/evaluation/visualization.py`.
- **Experiment (`knowledge/mdp/`):** `knowledge/mdp/mdp_discretization_tradeoff.py`, `knowledge/mdp/outputs/mdp_discretization_tradeoff/{tradeoff_results.csv, tradeoff_summary.json, discretization_tradeoff.png}`.
- **Docs (`knowledge/mdp/docs/`):** `knowledge/mdp/docs/discretization_tradeoff.md` + cập nhật `knowledge/mdp/README.md`.
- **Tests & Workflow:** `test/test_discretization_mdp.py`, `.agents/tests/mdp_discretization_tradeoff.md`, `.agents/logs/mdp_discretization_tradeoff.md`, `.agents/knowledge_extraction/`.

---

## Estimated Impact

- **Tạo mới:** `src/rl/discretizer.py`, `src/rl/tabular_mdp.py`, `knowledge/mdp/mdp_discretization_tradeoff.py`, `knowledge/mdp/docs/discretization_tradeoff.md`, `knowledge/mdp/outputs/mdp_discretization_tradeoff/*`, `test/test_discretization_mdp.py`, workflow records `.agents/`.
- **Chỉnh sửa:** `src/rl/__init__.py`, `src/evaluation/visualization.py`, `knowledge/mdp/README.md`.
- **Không đụng tới:** `src/rl/{types,policies,rollout,logger}.py`, 3 script rollout cũ trong `knowledge/mdp/`, `labs/lab1/*`, `docs/learning/*`, `pyproject.toml`.

---

## Approval Gate (Bắt buộc)

- **TRẠNG THÁI HIỆN TẠI: APPROVED** — Kỹ sư đã duyệt Plan. Chuyển sang `EXECUTION.md`.
