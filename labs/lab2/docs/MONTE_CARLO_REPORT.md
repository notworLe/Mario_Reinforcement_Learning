---
title: Lab 2 — Báo Cáo Thí Nghiệm Monte Carlo Control (FrozenLake 4x4)
doc_type: Experiment Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-29
updated: 2026-12-29
version: 1.0.0
status: active
---

# Báo Cáo Thí Nghiệm — Monte Carlo Control (`FrozenLake-v1`)

> **Script thực thi:** [monte_carlo_experiments.py](../scripts/use_case/monte_carlo_experiments.py) · **Bản scratch gốc:** [MONTE_SCRATH.py](../scripts/use_case/MONTE_SCRATH.py) · **Dữ liệu CSV:** [slippery/summary.csv](../outputs/monte_carlo_experiments/slippery/summary.csv) | [det/summary.csv](../outputs/monte_carlo_experiments/det/summary.csv)

---

## 1. Mục tiêu

- Kiểm chứng **Monte Carlo Control** (học không cần mô hình, cập nhật cuối mỗi episode từ return thực tế $G_t$) trên `FrozenLake-v1` (4×4).
- Trả lời 2 câu hỏi thực nghiệm: **tại sao cấu hình ban đầu học kém (`4.6%`)** và **cần cấu hình + bao nhiêu episode để agent đạt ngưỡng tối ưu (~`73%`)**.
- Đối chiếu trực tiếp với **Random Baseline (`0.8%`)** và **Q-learning Phase 1 (`73.6%`)** trên cùng bộ seed đánh giá.

---

## 2. Thiết lập thí nghiệm

- **Môi trường:** `FrozenLake-v1` (`map_name="4x4"`, `|S|=16`, `|A|=4`, `max_steps=100`, `gamma=0.99`).
- **Quy tắc cập nhật cuối episode (duyệt ngược):**
  $$G_t = r_t + \gamma G_{t+1}, \qquad Q(s, a) \leftarrow Q(s, a) + \alpha\big(G_t - Q(s, a)\big)$$
- **Đánh giá (Eval):** `500` episode Greedy ($\varepsilon=0$), cố định `seed = 100248..100747` (trùng hoàn toàn Phase 1).
- **5 cấu hình khảo sát (`train seed = 248`):**

| Mã | Biến thể MC | Bước học ($\alpha$) | Lịch $\varepsilon$ | Số episode | Ý nghĩa kiểm thử |
|---|---|---|---|---:|---|
| **E1** | Every-Visit | `0.1` | `0.1` cố định | 10,000 | Mốc gốc từ `MONTE_SCRATH.py` |
| **E2** | Every-Visit | `0.01` | `1.0 → 0.05` (`0.9997`) | 10,000 | Cô lập tác động của $\alpha$ nhỏ + giảm $\varepsilon$ |
| **E3** | **First-Visit** | `0.01` | `1.0 → 0.05` (`0.9997`) | 10,000 | Cô lập tác động của **First-Visit** |
| **E4** | **First-Visit** | `0.01` | `1.0 → 0.05` (`0.99985`) | 25,000 | Tăng số episode cho hội tụ sâu |
| **E5** | **First-Visit** | `1 / N(s,a)` | `1.0 → 0.05` (`0.99985`) | 25,000 | Trung bình mẫu chuẩn (sample average) |

---

## 3. Kết quả định lượng (Train & Eval 500 episodes)

### 3.1. Mặt băng trơn (`is_slippery=True`)

| Cấu hình | Train 1k cuối (%) | Eval Win (%) | Hole (%) | Trunc (%) | Steps (All / Win) | Thời gian | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|---|
| *Random Baseline* | — | *0.8%* | *99.2%* | *0.0%* | *7.2 / 12.5* | — | — |
| **E1** (Every-Visit, `a=0.1`, 10k) | 6.1% | 4.6% | 95.4% | 0.0% | 9.3 / 12.3 | 4.91s | [E1.npy](../outputs/monte_carlo_experiments/slippery/models/E1_scratch_every_visit.npy) |
| **E2** (Every-Visit, `a=0.01`, 10k) | 5.4% | 6.4% | 93.6% | 0.0% | 5.7 / 10.5 | 4.77s | [E2.npy](../outputs/monte_carlo_experiments/slippery/models/E2_every_visit_tuned.npy) |
| **E3** (First-Visit, `a=0.01`, 10k) | 45.5% | **62.6%** | 26.4% | 11.0% | 46.0 / 39.7 | 15.93s | [E3.npy](../outputs/monte_carlo_experiments/slippery/models/E3_first_visit_10k.npy) |
| **E4** (First-Visit, `a=0.01`, 25k) | 52.9% | **72.2%** | 20.2% | 7.6% | 40.5 / 34.5 | 33.27s | [E4.npy](../outputs/monte_carlo_experiments/slippery/models/E4_first_visit_25k.npy) |
| **E5** (First-Visit, `1/N`, 25k) | 52.1% | **73.0%** | 19.6% | 7.4% | 40.5 / 35.1 | 34.32s | [E5.npy](../outputs/monte_carlo_experiments/slippery/models/E5_first_visit_sample_avg_25k.npy) |
| *Q-learning (Phase 1, 10k)* | *70.6%* | *73.6%* | *15.4%* | *11.0%* | *44.0 / 36.8* | *~20s* | [q_table.npy](../outputs/frozenlake_4x4_slippery/q_table.npy) |

### 3.2. Đối chiếu không trơn (`is_slippery=False`, chạy nhanh `--det --quick`)

| Cấu hình | Train 1k cuối (%) | Eval Win (%) | Hole / Trunc (%) | Steps (All / Win) | Thời gian |
|---|---:|---:|---:|---:|---:|
| *Random Baseline* | — | *1.0%* | *99.0% / 0.0%* | — | — |
| **E1** (Every-Visit, 10k) | 88.6% | **100.0%** | 0.0% / 0.0% | 6.0 / 6.0 | 4.87s |
| **E3** (First-Visit, 10k) | 92.6% | **100.0%** | 0.0% / 0.0% | 6.0 / 6.0 | 3.66s |
| **E5** (First-Visit `1/N`, 25k) | 95.6% | **100.0%** | 0.0% / 0.0% | 6.0 / 6.0 | 16.68s |

---

## 4. Kết quả Inference thực chiến (`seed = 100248`, Greedy)

### 4.1. Đối chiếu quỹ đạo trên mặt băng trơn (`is_slippery=True`)
| Cấu hình | Kết quả Ván 1 | Số bước | Reward | Quỹ đạo tóm tắt |
|---|---|---:|---:|---|
| **E1** | `HOLE` | 10 | `0` | `0(R) → 4(R) → 8(U) → ... → [7]` *(rơi lỗ 7)* |
| **E2** | `HOLE` | 7 | `0` | `0(D) → 0(D) → 1(D) → 4(D) → [5]` *(rơi lỗ 5)* |
| **E3** | **`GOAL`** | 72 | `+1` | `0(L) → ... → [15]` *(về đích nhưng còn vòng vèo)* |
| **E4** | **`GOAL`** | **14** | `+1` | `0(L) → 0(L) → 4(L) → ... → [15]` *(bám tường trái an toàn)* |
| **E5** | **`GOAL`** | **14** | `+1` | `0(L) → 0(L) → 4(L) → ... → [15]` *(Ván 2 `seed=100249`: `GOAL` 24 bước)* |

*(Bản không trơn `--det`: cả `E1`, `E3`, `E5` đều về đích `GOAL` trong đúng **6 bước** tối ưu theo 3 tuyến khác nhau.)*

### 4.2. Chính sách tối ưu $\pi^*(s)$ của mô hình tốt nhất (`E5`, `slippery=True`)
```text
 0:L  |  1:U  |  2:D  |  3:U
 4:L  |   H   |  6:R  |   H
 8:U  |  9:D  | 10:L  |   H
  H   | 13:R  | 14:D  |   G
```

---

## 5. Biểu đồ minh họa (`is_slippery=True`)

![Learning Curves Monte Carlo Control](../outputs/monte_carlo_experiments/slippery/mc_learning_curves.png)

![So sánh Eval 500 episodes giữa 5 cấu hình Monte Carlo](../outputs/monte_carlo_experiments/slippery/mc_eval_comparison.png)

![Heatmap V(s) và Chính sách tối ưu của E5](../outputs/monte_carlo_experiments/slippery/best_mc_policy_heatmap.png)

*(Biểu đồ bản không trơn `--det`: [mc_learning_curves.png](../outputs/monte_carlo_experiments/det/mc_learning_curves.png) · [mc_eval_comparison.png](../outputs/monte_carlo_experiments/det/mc_eval_comparison.png) · [best_mc_policy_heatmap.png](../outputs/monte_carlo_experiments/det/best_mc_policy_heatmap.png).)*

---

## 6. Nhận xét cốt lõi

1. **First-Visit là yếu tố quyết định trên môi trường trượt (`6.4% → 62.6%` ở cùng `10k` ep):** Khi băng trơn, một ván thua dễ lặp đi lặp lại ở ô `0 ↔ 4` hàng chục lần (`G = 0`). **Every-Visit** (`E1`, `E2`) phạt lặp cùng một ô hàng chục lần trong 1 ván xui làm sụp giá trị $Q$, trong khi **First-Visit** (`E3–E5`) chỉ tính mỗi cặp `(s, a)` tối đa **1 lần/ván**, khắc phục triệt để sai lệch vòng lặp.
2. **Môi trường tất định che giấu nhược điểm Every-Visit:** Khi `is_slippery=False`, không có trượt ngược nên `E1` cũng đạt `100.0%` trong 6 bước — chỉ khi bật nhiễu trượt mới lộ rõ khác biệt giữa Every-Visit và First-Visit.
3. **Số episode cần để hội tụ:** Với First-Visit trên `is_slippery=True`, `10k` ep đạt `62.6%`, cần **`25k` ep** để tiệm cận đỉnh **`72.2% – 73.0%`** (và bước học `1/N` ổn định nhỉnh hơn `alpha=0.01`: `73.0%` vs `72.2%`).
4. **Monte Carlo vs Q-learning (TD):** Cùng đạt chất lượng chính sách tương đương (`73.0%` vs `73.6%`), nhưng **MC cần gấp ~2.5× số episode** (`25k` vs `10k`) và lâu hơn (`34.3s` vs `~20s`) do return cả ván $G_t$ có phương sai cao hơn bootstrap từng bước của Q-learning.

---

## 7. Tái lập kết quả

```powershell
# Chạy full pipeline 5 cấu hình (Train + Save .npy + Eval + Inference + CSV & 3 PNG)
python labs/lab2/scripts/use_case/monte_carlo_experiments.py

# Chạy bản không trơn (3 cấu hình đại diện)
python labs/lab2/scripts/use_case/monte_carlo_experiments.py --det --quick

# Chạy riêng Inference từ các checkpoint .npy đã lưu (thêm --render để xem Pygame)
python labs/lab2/scripts/use_case/monte_carlo_experiments.py --inference-only
python labs/lab2/scripts/use_case/monte_carlo_experiments.py --inference-only --exp E5 --episodes 3 --render
```
