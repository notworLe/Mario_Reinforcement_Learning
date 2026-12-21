---
title: Baseline Random Agent & Phân tích Learning Curve (Lab 1)
doc_type: Learning
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-14
updated: 2026-12-14
version: 0.1.0
status: draft
---

# 02. Random Agent Baseline (CartPole-v1)

Ghi nhận kết quả thực nghiệm từ [`labs/lab1/scripts/random_agent.py`](../../labs/lab1/scripts/random_agent.py) (`200 episodes`, `seed=42`) và trả lời 4 câu hỏi cốt lõi về vai trò của Policy trong RL.

---

## 1. Kết quả thực nghiệm (200 episodes, `seed=42`)

| Chỉ số | Giá trị |
| :--- | :--- |
| Reward trung bình toàn bộ | `23.76 ± 14.05` |
| Min / Max reward | `9` / `91` *(tối đa của game là `500`)* |
| Trung bình nửa đầu (`100 ep`) | `25.22` |
| Trung bình nửa sau (`100 ep`) | `22.31` |
| Biểu đồ Learning Curve | [`labs/lab1/outputs/phase1/random_agent_learning_curve.png`](../../labs/lab1/outputs/phase1/random_agent_learning_curve.png) |

---

## 2. Trả lời 4 câu hỏi Lab 1

### 1. Reward trung bình của Random Agent là bao nhiêu?
- Trong thí nghiệm 200 episodes (`seed=42`): **`23.76 ± 14.05`** (thông thường trên `CartPole-v1`, Random Agent dao động quanh **`20 – 24`**).
- Con số này rất thấp so với ngưỡng tối đa `500` bước của môi trường.

### 2. Có xu hướng tăng theo thời gian không?
- **Không.** Nửa đầu đạt `25.22`, nửa sau là `22.31` — đường trung bình trượt chỉ dao động ngẫu nhiên lên xuống quanh mức ~23, hoàn toàn **đi ngang**.
- Lý do: Agent không lưu kinh nghiệm và không cập nhật tham số sau các episode trước.

### 3. Random Agent có hội tụ không?
Cần phân biệt rõ 2 nghĩa của từ "hội tụ":
- **Hội tụ về policy tối ưu (Learning convergence): KHÔNG.** Agent không học gì cả nên hiệu năng không bao giờ tiến tới mục tiêu `500`.
- **Hội tụ thống kê (Statistical convergence): CÓ** — theo *Luật số lớn (Law of Large Numbers)*, đường **reward trung bình tích lũy** sẽ dần ổn định quanh giá trị kỳ vọng cố định (~22–24), chứ không phải do Agent chơi giỏi lên.

### 4. Vì sao cần một Policy học được (Learned Policy)?
- **Tận dụng trạng thái (`obs`):** Random Agent phớt lờ hoàn toàn `obs` (không quan tâm gậy đang nghiêng trái hay phải). Một policy học được $\pi(a \mid s)$ biết nhìn trạng thái hiện tại để chọn hành động phù hợp (vd: gậy nghiêng phải → đẩy xe sang phải).
- **Cải thiện qua phản hồi (`reward`):** Policy học được cập nhật chiến lược dựa trên reward để tăng dần tổng điểm dài hạn (từ ~23 lên `500` ở CartPole, hoặc học cách nhảy qua hố/tránh quái để qua màn ở Mario).
- **Đóng vai trò baseline so sánh:** Random Agent cho biết "điểm sàn" khi chưa học; bất kỳ thuật toán RL nào (DQN, PPO...) phải vượt xa đường baseline này mới chứng minh được là **đang thực sự học**.
