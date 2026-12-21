---
title: Discretization & Data-vs-Compute Trade-off Experiment (Model-Based MDP)
doc_type: Task
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Task: `mdp_discretization_tradeoff`

## Task Metadata

- **Name:** `mdp_discretization_tradeoff`
- **Status:** `Done`
- **Owner:** `notworLe`
- **Pipeline:** `MODEL_PIPELINE.md` *(Controlled RL Discretization Experiment)*
- **Version:** `0.1.0`
- **Priority:** `High`

---

## Objective

Xây dựng pipeline Model-Based MDP rời rạc (Discretization → Sampling → Sparse Transition/Reward Model `P[a], R[a]` → Value Iteration → Evaluation trên `CartPole-v1` thật) trong core `src/`, sau đó chạy thí nghiệm trade-off theo `NB ∈ {4, 6, 8, 10, 14, 18}` dưới **2 chế độ lấy mẫu**:
1. **Fixed samples:** cố định `500,000` transitions cho mọi `NB`.
2. **Proportional samples:** tỷ lệ theo số trạng thái `50 × NB⁴` transitions (trung bình `25` samples / cặp `(s, a)`).

So sánh 2 đường return, vẽ 2 biểu đồ (`Return vs NB` và `VI Time vs NB` trục y log), và viết tài liệu đọc giải ngắn gọn tại `knowledge/mdp/docs/discretization_tradeoff.md`.

---

## Background

Tiếp nối cụm thực nghiệm trong `knowledge/mdp/`: sau khi hiểu trực quan `(s, a, r, s2)` và so sánh 3 heuristic policies, cần định lượng trực tiếp **trade-off của việc rời rạc hóa state space** ($S = NB^4 + 1$):
- Tăng `NB` giúp ô nhỏ hơn (giảm sai số rời rạc hóa) nhưng làm $S = NB^4$ phình theo lũy thừa (Curse of Dimensionality).
- Khi số mẫu cố định (`500k`), mật độ mẫu trên mỗi `(s, a)` giảm mạnh ở `NB` lớn → $\hat{P}$ nhiễu / thiếu coverage → return có thể chững hoặc tụt.
- Khi số mẫu tăng tỷ lệ (`50 × NB⁴`), so sánh 2 đường return giúp chứng minh thực nghiệm: **bottleneck thật sự là dữ liệu (mật độ mẫu / ô), không chỉ là thời gian tính toán**.

---

## Inputs

- **Environment:** `CartPole-v1` (`gymnasium 1.4.0`), state 4D `[x, v, theta, omega]`, `n_actions = 2`.
- **Bounds rời rạc hóa:** `x ∈ [-2.4, 2.4]`, `v ∈ [-3.0, 3.0]`, `theta ∈ [-12°, +12°]` (`±0.20944 rad`), `omega ∈ [-3.0, 3.0]`.
- **Grid thí nghiệm:** `NB ∈ {4, 6, 8, 10, 14, 18}` → `NB⁴ ∈ {256, 1_296, 4_096, 10_000, 38_416, 104_976}`.
- **2 chế độ mẫu:**
  - Fixed: `n_samples = 500_000`
  - Proportional: `n_samples = 50 * NB**4` (`12_800` → `5_248_800`)
- **Evaluation:** `100` episodes trên môi trường `gym.make("CartPole-v1")` thật (`seed` cố định) cho mỗi `(regime, NB)`.
- **Dependencies sẵn có:** `gymnasium`, `numpy`, `scipy` (đã cài sẵn trong virtualenv — dùng `scipy.sparse.csr_matrix`), `matplotlib`.

---

## Problem Definition

- **Metrics cần đo cho mỗi `(regime, NB)`:**
  - Chi phí: `NB`, `NB**4`, `sum(P[a].nnz)`, `t_vi` (`perf_counter` quanh Value Iteration), `t_sample`, `t_build`, `vi_iters`.
  - Chất lượng model: `Coverage` (`% (s, a)` trong `2 * NB**4` có `≥ 1` sample).
  - Độ chính xác cuối cùng: `Mean return` và `% đạt 500` qua `100` episodes trên env `CartPole-v1` thật.
- **Outputs:**
  1. Core tái sử dụng trong `src/rl/` (`discretizer.py`, `tabular_mdp.py`) và hàm vẽ mới trong `src/evaluation/visualization.py`.
  2. Script chạy thí nghiệm: `knowledge/mdp/mdp_discretization_tradeoff.py`.
  3. Artifacts tại `knowledge/mdp/outputs/mdp_discretization_tradeoff/` (`tradeoff_results.csv`, `tradeoff_summary.json`, `discretization_tradeoff.png`).
  4. Báo cáo giải thích ngắn gọn tại `knowledge/mdp/docs/discretization_tradeoff.md` (và liên kết từ `knowledge/mdp/README.md`).

---

## Constraints

- **No fabricated numbers:** Toàn bộ số liệu trong bảng và phân tích phải lấy từ kết quả chạy thật.
- **Exact physics parity:** Nếu dùng bước vật lý CartPole vectorized để lấy mẫu nhanh 5.25M transitions, bắt buộc viết unit test kiểm tra độ khớp số học (`max_abs_diff < 1e-6`, `terminated` khớp 100%) với `gym.make("CartPole-v1")` thật; đồng thời pha **đánh giá `run(policy, 100)` luôn chạy trên `gym.make("CartPole-v1")` thật**.
- **No breaking changes:** Giữ nguyên toàn bộ API và `10/10` test hiện có trong `test/test_mdp_rollout.py`.
- **No new dependencies:** Chỉ dùng `numpy`, `scipy`, `gymnasium`, `matplotlib` sẵn có.

---

## Assumptions

1. **Cách lấy mẫu transition cho bài toán phân lập trade-off:** Lấy mẫu đồng đều trên hộp trạng thái hợp lệ `s ~ Uniform(bounds)`, `a ~ Uniform({0, 1})` rồi bước 1 bước qua động lực học chính xác của `CartPole-v1`. Lý do: trực tiếp khớp với định mức `50 × NB⁴` (`25` mẫu / `(s, a)` trên toàn lưới) và đo đúng `Coverage` của toàn không gian `(s, a)` thay vì bị kẹt ở ống `< 10%` gần gốc tọa độ như random rollout từ `env.reset()`.
2. **Tham số Value Iteration:** `gamma = 0.99`, `tol = 1e-4`, `max_iter = 1000`, trạng thái hấp thụ `TERM = NB**4` với `V[TERM] = 0.0`; cặp `(s, a)` chưa từng có mẫu giữ `Q(s, a) = 0.0`.
3. **Đánh giá policy:** Chạy đúng `100` episodes trên `gym.make("CartPole-v1")` thật với tập `100` seed cố định giống nhau cho mọi `(regime, NB)` (vd `eval_seed = 10_000 .. 10_099`) để so sánh công bằng không nhiễu seed.
4. **Đường dẫn output docs:** Đặt tài liệu giải thích ngắn gọn tại `knowledge/mdp/docs/discretization_tradeoff.md` đúng thư mục `knowledge/mdp/docs` Kỹ sư chỉ định, và thêm 1 dòng liên kết trong `knowledge/mdp/README.md`.

---

## Validation Checklist

- [x] Đã kiểm tra `scipy` có sẵn trong môi trường và đối chiếu phương trình vật lý `CartPoleEnv.step`
- [x] Rõ các metric, 2 chế độ lấy mẫu và cấu trúc output
- [x] Kỹ sư xác nhận Assumptions (đặc biệt cách lấy mẫu uniform vs rollout) và duyệt `plan.md`
