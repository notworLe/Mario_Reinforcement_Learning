---
title: Knowledge Extraction — Discretization Bias vs Sample-Density Bottleneck in Tabular MDP
doc_type: Knowledge Extraction
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: verified
---

# Knowledge Extraction: `mdp_discretization_tradeoff`

## 1. Data Density (Not Just Compute) Is the Real Bottleneck at High Discretization Resolution

- **Category:** Model Engineering / Experiment Design
- **Description:** Khi rời rạc hóa không gian trạng thái $d$ chiều thành $NB^d$ trạng thái để xây Model-Based MDP ($\hat{P}, \hat{R}$) và giải Value Iteration:
  - Ở `NB` nhỏ (`4–8`), hiệu năng bị giới hạn bởi **Discretization Bias / Aliasing** — tăng gấp `39×` dữ liệu (`12.8k → 500k` ở `NB=4`) không cải thiện return (`206.73` vs `206.67`).
  - Ở `NB` lớn (`14 → 18`), nếu giữ số mẫu cố định (`500k`), mật độ mẫu trên mỗi `(s, a)` tụt xuống `2.38` và `Coverage` giảm còn `90.73%`, khiến $\hat{P}$ nhiễu nặng và return **sập từ `471.68` (`83%` đạt 500) xuống `241.00` (`7%`)**.
  - Khi giữ mật độ mẫu hằng số (`50 × NB⁴` = `25 mẫu/(s,a)`), return tăng đơn điệu lên `492.61` (`NB=14`) và **`500.00 ± 0.0` (`100%` đạt 500 tại `NB=18`)**.
- **Evidence:** Thực nghiệm có kiểm soát trên `CartPole-v1` (`.agents/tests/mdp_discretization_tradeoff.md`, `knowledge/mdp/outputs/mdp_discretization_tradeoff/tradeoff_summary.json`, `100` episodes thật `seed=10000..10099`).
- **Recommendation:** Khi chọn độ phân giải rời rạc hóa cho bài toán tabular MDP, phải gắn trực tiếp `NB` với ngân sách mẫu $N = \Theta(NB^d)$ và chọn điểm khuỷu tay (`NB=14` trên `CartPole-v1`); với bài toán chiều cao như ảnh game Mario ($d \gg 4$), phương pháp bảng rời rạc bất khả thi về dữ liệu → chuyển sang Function Approximation (DQN/PPO).

---

## 2. Vectorized Physics Sampler + CSR Sparse Matrix + Parity Test Pattern

- **Category:** Performance / Engineering Best Practice
- **Description:** Dùng chunked vectorized NumPy dynamics (`500k` mẫu/chunk) kết hợp tích lũy `scipy.sparse.csr_matrix` giúp xây và giải Value Iteration cho `104,976` states × `5.25M` transitions chỉ trong vài giây với RAM thấp, thay vì hàng phút trong vòng lặp Python đơn lẻ.
- **Evidence:** Benchmark 12 cấu hình hoàn thành trong `40s` (`.agents/tests/mdp_discretization_tradeoff.md`), kèm unit test `test_vectorized_cartpole_physics_matches_real_gymnasium` xác minh sai số `< 1e-6` và `1,000/1,000` khớp `terminated` với `gym.make("CartPole-v1")`.
- **Recommendation:** Mọi bộ tăng tốc mô phỏng / lấy mẫu offline phải đi kèm unit test kiểm chứng parity trực tiếp với môi trường gốc, và bước đánh giá cuối (`evaluate_policy`) bắt buộc chạy trên môi trường gốc thật để không bao giờ rò rỉ sai số mô phỏng vào metric báo cáo.
