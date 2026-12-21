---
title: MDP Rollout & Policy Experiments (CartPole-v1)
doc_type: Experiment Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.2.0
status: approved
---

# Thực nghiệm MDP & So sánh Policy (`CartPole-v1`)

Tài liệu ngắn gọn tổng hợp toàn bộ tiến trình xây dựng core MDP tái sử dụng trong `src/` và 3 thí nghiệm policy liên tiếp trên cùng tập kiểm chứng `CartPole-v1` (`20` episodes, `seed = 42..61`, trần `500` bước, biên `terminated`: `|x| > 2.4` hoặc `|θ| > 12°`).

---

## 1. Tiến trình từng bước đã làm

1. **Bước 1 — Khởi tạo core MDP & Baseline `action = 0`:**
   - Xây dựng module tái sử dụng: [`src/rl/types.py`](../../../src/rl/types.py), [`src/rl/rollout.py`](../../../src/rl/rollout.py), [`src/rl/logger.py`](../../../src/rl/logger.py), [`src/evaluation/visualization.py`](../../../src/evaluation/visualization.py).
   - Tạo [`learning/mdp/scripts/mdp_action0_rollout.py`](../scripts/mdp_action0_rollout.py) chạy `ConstantActionPolicy(0)`, in trực tiếp `(s, a, r, s2)`, lưu log CSV/JSON và vẽ 3 trục `(r, a, θ)` theo step.
2. **Bước 2 — Thêm Heuristic theo góc & vận tốc góc (`AngleVelocityPolicy`):**
   - Tạo [`src/rl/policies.py`](../../../src/rl/policies.py) với `a = 1 if (θ + θ_dot) > 0 else 0`; nâng cấp `visualization.py` hỗ trợ marker `truncated=True` và episode dài.
   - Chạy thí nghiệm qua [`learning/mdp/scripts/mdp_angle_velocity_rollout.py`](../scripts/mdp_angle_velocity_rollout.py) và phân tích nguyên nhân 2 episode thất bại.
3. **Bước 3 — Thêm Linear Full-State Policy (`LinearStatePolicy`):**
   - Bổ sung `LinearStatePolicy` với trọng số `(0.05, 0.1, 1.0, 1.0)` cho `a = 1 if (0.05*x + 0.1*x_dot + θ + θ_dot) > 0 else 0` vào [`src/rl/policies.py`](../../../src/rl/policies.py).
   - Chạy thí nghiệm kiểm chứng qua [`learning/mdp/scripts/mdp_full_state_rollout.py`](../scripts/mdp_full_state_rollout.py) để kiểm tra khả năng triệt tiêu lỗi trôi vị trí xe `x`.
4. **Bước 4 — Rời rạc hóa State Space, Sparse MDP, Value Iteration & Trade-off (`Fixed 500k` vs `50 × NB⁴`):**
   - Xây dựng [`src/rl/discretizer.py`](../../../src/rl/discretizer.py) và [`src/rl/tabular_mdp.py`](../../../src/rl/tabular_mdp.py), chạy benchmark [`learning/mdp/scripts/mdp_discretization_tradeoff.py`](../scripts/mdp_discretization_tradeoff.py) trên `NB ∈ {4, 6, 8, 10, 14, 18}`.
   - Xem báo cáo đọc giải ngắn gọn tại [`discretization_tradeoff.md`](discretization_tradeoff.md).

---

## 2. Bảng so sánh thực nghiệm (`seed = 42..61`, `20` episodes)

| Bước | Policy | Luật chọn hành động | Steps (`min / mean / max`, `std`) | `terminated` / `truncated` | `max|x|` (`≤ 2.4`) | `max|θ|` (`≤ 12°`) | Transitions |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `ConstantActionPolicy(0)` | `a = 0` | `8 / 9.50 / 10` (`0.67`) | `20/20` / `0/20` | `0.2202` | `15.05°` | `190` |
| 2 | `AngleVelocityPolicy` | `(θ + θ_dot) > 0` | `320 / 485.75 / 500` (`44.36`) | `2/20` / `18/20` | `2.4045` | `2.80°` | `9,715` |
| 3 | `LinearStatePolicy` | `(0.05x + 0.1x_dot + θ + θ_dot) > 0` | `500 / 500.00 / 500` (`0.00`) | `0/20` / `20/20` | `1.7352` | `3.19°` | `10,000` |

---

## 3. Phân tích ngắn từng policy

- **`ConstantActionPolicy(0)`:** Minh họa trực tiếp cơ chế **Transition + Reward + Terminal** — đẩy trái liên tục làm góc `θ` tăng dần và vượt ngưỡng `+12°` sau `8–10` bước (`20/20 terminated`).
- **`AngleVelocityPolicy` (`θ + θ_dot > 0`):** Dập dao động góc gậy tốt (`θ` dao động quanh `0° ± 0.5°`, `max|θ| = 2.80°`), đạt `18/20` trọn `500` bước. Tuy nhiên `2/20` episode bị `terminated=True` do **trôi xe vượt biên `|x| > 2.4`** trong khi gậy gần thẳng (Ep 14, `seed=56`, `395` steps: `x=+2.4045, θ=-0.10°`; Ep 18, `seed=60`, `320` steps: `x=-2.4032, θ=+0.27°`) vì policy không xét `(x, x_dot)`.
- **`LinearStatePolicy` (`0.05x + 0.1x_dot + θ + θ_dot > 0`):** Khắc phục triệt để lỗi trôi xe — đạt **`20/20` trọn `500` bước (`mean = 500.00`, `terminated = 0/20`)**. Kéo `max|x|` giảm từ `2.4045` xuống **`1.7352`** (cách an toàn biên `2.4`), chỉ đánh đổi nhẹ `max|θ|` tăng từ `2.80°` lên **`3.19°`** (vẫn rất xa ngưỡng đổ `12°`) do xe chủ động nghiêng nhẹ gậy để đưa vị trí `x` về gần tâm.

---

## 4. Tái lập & Artifacts

```powershell
python learning/mdp/scripts/mdp_action0_rollout.py          # Bước 1: ConstantActionPolicy(0)
python learning/mdp/scripts/mdp_angle_velocity_rollout.py   # Bước 2: AngleVelocityPolicy
python learning/mdp/scripts/mdp_full_state_rollout.py       # Bước 3: LinearStatePolicy (full-state)
python learning/mdp/scripts/mdp_discretization_tradeoff.py  # Bước 4: Discretization Trade-off (500k vs 50*NB^4)
python -m unittest discover -s test -p "test_*.py" -v
```

- **Step 1 logs & plot:** [`episode_summary.json`](../outputs/mdp_action0_rollout/episode_summary.json) · [`transitions.csv`](../outputs/mdp_action0_rollout/transitions.csv) · [`mdp_action0_trajectories.png`](../outputs/mdp_action0_rollout/mdp_action0_trajectories.png)
- **Step 2 logs & plot:** [`episode_summary.json`](../outputs/mdp_angle_velocity_rollout/episode_summary.json) · [`transitions.csv`](../outputs/mdp_angle_velocity_rollout/transitions.csv) · [`mdp_angle_velocity_trajectories.png`](../outputs/mdp_angle_velocity_rollout/mdp_angle_velocity_trajectories.png)
- **Step 3 logs & plot:** [`episode_summary.json`](../outputs/mdp_full_state_rollout/episode_summary.json) · [`transitions.csv`](../outputs/mdp_full_state_rollout/transitions.csv) · [`mdp_full_state_trajectories.png`](../outputs/mdp_full_state_rollout/mdp_full_state_trajectories.png)
- **Step 4 report & artifacts:** [`discretization_tradeoff.md`](discretization_tradeoff.md) · [`tradeoff_results.csv`](../outputs/mdp_discretization_tradeoff/tradeoff_results.csv) · [`tradeoff_summary.json`](../outputs/mdp_discretization_tradeoff/tradeoff_summary.json) · [`discretization_tradeoff.png`](../outputs/mdp_discretization_tradeoff/discretization_tradeoff.png)
