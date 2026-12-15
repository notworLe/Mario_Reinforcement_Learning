---
title: Knowledge Extraction — Multi-Step Rollout Validation & Compounding Unseen Failures in Empirical MDPs
doc_type: Knowledge Extraction
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 1.0.0
status: verified
---

# Knowledge Extraction: `lab1_phase2_model_audit`

## 1. High Single-Step Coverage (90.75%) Still Causes Severe Multi-Step Rollout Failure (81.8%)

- **Category:** Model Engineering / RL Diagnostics
- **Description:** Trong mô phỏng đa bước $s_{t+1} \sim \hat{P}(\cdot \mid s_t, a_t)$, xác suất sống qua $H$ bước liên tiếp mà không gặp ô trống là $\approx (\text{Coverage})^H$. Vì vậy ngay cả khi độ phủ từng bước tưởng khá cao (`90.75%` ở `NB=18`, `λ=2.38`), sau $H \approx 20$ bước chỉ còn $0.9075^{20} \approx 14\%$ quỹ đạo không vấp ô trống — thực tế **`81.80%`** episode mô phỏng bị dừng sớm do `unseen`, kéo độ dài trung bình tụt từ `25.22` (thật) xuống `9.02`.
- **Evidence:** Thực nghiệm Phase 2 (`labs/lab1/outputs/phase2/summary.csv`, `.agents/tests/lab1_phase2_model_audit.md`) với `10,000` episodes mô phỏng trong $\hat{P}$ vs `100` episodes thật trên `CartPole-v1`.
- **Recommendation:** Không dùng ngưỡng `Coverage ~ 90%` làm tiêu chuẩn đủ dữ liệu cho Model-Based MDP đa bước; yêu cầu `Coverage ≈ 100%` (`n_min > 0`, `λ >= 25`) hoặc kiểm tra trực tiếp `unseen_stop_pct` qua mô phỏng đa bước.

---

## 2. Uniform Box Sampling Over Coarse Bins Induces Premature-Failure Bias Near CartPole Center

- **Category:** Model Engineering / Discretization Bias
- **Description:** Trên `CartPole-v1`, trạng thái khởi tạo thật nằm trong vùng siêu hẹp `[-0.05, 0.05]^4`, nhưng khi lấy mẫu đều trên các bin rộng (vd `NB = 4..10`), bin trung tâm trộn cả trạng thái đứng yên gần `0` với các trạng thái có vận tốc `|v|, |ω|` lớn tới biên bin. Kết quả là khi rollout random từ bin trung tâm trong $\hat{P}$, phân phối độ dài bị lệch ngắn hơn thực tế (`13.53` ở `NB=4` → `17.48` ở `NB=10` → `19.14` ở `NB=14`, so với thật `25.22 ± 14.12`).
- **Evidence:** Phân tích phân phối 6 `NB` tại `labs/lab1/outputs/phase2/q2_model_vs_real_dist.png` và `labs/lab1/docs/PHASE2.md` (W1 giảm đơn điệu từ `11.70` xuống `6.09` khi tăng `NB` từ `4 → 14` với `unseen ≈ 0%`).
- **Recommendation:** Khi đánh giá độ chính xác của mô hình rời rạc $\hat{P}$, luôn so sánh **cả phân phối** (`mean ± std`, histogram, `W1`/`KS`) giữa mô phỏng trong $\hat{P}$ (`10,000` ep để `SE` nhỏ) và môi trường thật (`100` ep), đồng thời ghi nhận giới hạn phạm vi của random rollout (chỉ kiểm chứng vùng gần tâm).
