---
title: Knowledge Extraction — Failure Mode of Angle-Only CartPole Heuristic
doc_type: Knowledge Extraction
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: verified
---

# Knowledge Extraction: `add_angle_velocity_policy`

## 1. Angle + Angular-Velocity Heuristic (`theta + theta_dot > 0`) Fails by Cart Drift, Not Pole Fall

- **Category:** Model Engineering / Error Analysis
- **Description:** Trên `CartPole-v1`, policy phản hồi tuyến tính `a = 1 if (theta + theta_dot) > 0 else 0` dập dao động góc gậy cực tốt (đưa `θ` về dao động quanh `0° ± 0.5°`, đạt trung bình `485.75 / 500` bước qua 20 episodes), nhưng vẫn có tỷ lệ `terminated=True` vì bỏ qua vị trí xe `x` và vận tốc xe `v` — xe trôi dần ra khỏi biên `|x| > 2.4` trong khi gậy gần như thẳng đứng.
- **Evidence:** Thực nghiệm 20 episodes (`seed=42..61`, `.agents/tests/add_angle_velocity_policy.md`):
  - `18/20` đạt `500` bước (`truncated=True`).
  - `2/20` bị `terminated=True`: Episode 14 (`395` bước, `final_x = +2.4045`, `final_theta = -0.10°`) và Episode 18 (`320` bước, `final_x = -2.4032`, `final_theta = +0.27°`).
- **Recommendation:** Khi dùng `AngleVelocityPolicy` làm heuristic baseline cho `CartPole-v1`, cần theo dõi cả `terminated` vs `truncated` và kiểm tra biên `x` trong error analysis (không chỉ nhìn góc `θ`). Để xây heuristic mạnh hơn hoặc đánh giá agent RL (DQN/PPO), hãy lấy `mean_reward = 485.75` (`seed=42`, 20 episodes) làm mốc baseline định lượng rõ ràng.

---

## 2. Full-State Linear Feedback (`+ 0.05x + 0.1x_dot`) Eliminates Cart Drift with Mild Angle Trade-off

- **Category:** Model Engineering / Controlled Experiment
- **Description:** Bổ sung thành phần hồi tiếp nhỏ theo vị trí và vận tốc xe (`0.05*x + 0.1*x_dot`) vào policy `theta + theta_dot > 0` triệt tiêu hoàn toàn lỗi trôi biên `|x| > 2.4` trên `CartPole-v1` nhờ cơ chế chủ động nghiêng nhẹ gậy để kéo xe về tâm.
- **Evidence:** Thực nghiệm có kiểm soát trên cùng 20 episodes (`seed=42..61`, `.agents/tests/mdp_full_state_policy_experiment.md`):
  - `AngleVelocityPolicy`: `mean = 485.75`, `terminated = 2/20`, `max|x| = 2.4045`, `max|θ| = 2.80°`.
  - `LinearStatePolicy(0.05, 0.1, 1.0, 1.0)`: `mean = 500.00`, `terminated = 0/20`, `truncated = 20/20`, `max|x| = 1.7352`, `max|θ| = 3.19°`.
- **Recommendation:** Khi thiết kế state representation hoặc reward/policy cho bài toán điều khiển cân bằng, cần bao gồm đủ cả biến vị trí/vận tốc toàn hệ thay vì chỉ biến góc cục bộ, và luôn theo dõi peak excursion của mọi biến có điều kiện `terminated` (cả `max|x|` lẫn `max|θ|`).

---

## 3. Distinguish `terminated` vs `truncated` Visually in RL Trajectory Plots

- **Category:** Model Engineering / Visualization
- **Description:** Trong Gymnasium (`>=1.0`), kết thúc episode gồm 2 ngữ nghĩa hoàn toàn khác nhau: `terminated=True` (thua / đạt terminal state của MDP) và `truncated=True` (hết giới hạn thời gian `max_episode_steps`, vd `500` ở `CartPole-v1`). Nếu biểu đồ chỉ vẽ marker cho `terminated` thì các episode thắng/sống trọn giới hạn không có dấu hiệu kết thúc phân biệt.
- **Evidence:** Kiểm tra trực quan `knowledge/mdp/outputs/mdp_angle_velocity_rollout/mdp_angle_velocity_trajectories.png` cho thấy tách rõ đỏ `X` (`terminated=True`) và tím `D` (`truncated=True`) giúp phân biệt ngay 2 episode thua sớm với 18 episode trụ đủ 500 bước.
- **Recommendation:** Mọi hàm vẽ trajectory RL trong `src/evaluation/` nên luôn phân biệt trực quan `terminated=True` và `truncated=True`, đồng thời tự động tắt dot marker từng bước khi `num_steps > 30` để giữ đồ thị sắc nét ở cả episode ngắn lẫn dài.
