---
title: MDP (Markov Decision Process) — Bản chất & Cách áp dụng
doc_type: Learning
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-14
updated: 2026-12-14
version: 0.1.3
status: draft
---

# 03. MDP (Markov Decision Process)

Giải đáp ngắn gọn: **MDP là gì**, **có phải chỉ để viết lý thuyết ra giấy không**, **áp dụng vào code thế nào**, và **dùng để làm gì** (liên hệ trực tiếp Lab 1 Phase 2 & dự án Mario).

---

## 1. MDP là gì?

**MDP (Markov Decision Process)** là bộ khung toán học mô hình hóa bài toán RL thành bộ 5 thành phần $(S, A, P, R, \gamma)$:

| Ký hiệu | Tên | Ý nghĩa thực tế | Ví dụ `CartPole-v1` |
| :--- | :--- | :--- | :--- |
| $S$ | State space | Tập trạng thái của môi trường | 4 biến `[x, v, angle, omega]` |
| $A$ | Action space | Tập hành động Agent chọn được | `{0: Trái, 1: Phải}` |
| $P(s' \mid s, a)$ | Transition probability | Xác suất chuyển sang $s'$ khi ở $s$ bấm $a$ *(luật vật lý game)* | Phương trình vật lý của xe & gậy |
| $R(s, a)$ | Reward function | Điểm thưởng/phạt khi thực hiện $a$ tại $s$ | `+1.0` mỗi bước trụ được |
| $\gamma \in [0, 1]$ | Discount factor | Mức độ coi trọng phần thưởng tương lai (`0`: ngắn hạn, `0.99`: dài hạn) | Thường chọn `0.95 – 0.99` |

### Tính chất Markov (vì sao có chữ "Markov"?)
Trạng thái tiếp theo $s_{t+1}$ **chỉ phụ thuộc vào trạng thái hiện tại $s_t$ và hành động $a_t$**, không cần nhớ toàn bộ quá khứ trước đó:

$$P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots) = P(s_{t+1} \mid s_t, a_t)$$

> **Liên hệ Mario:** 1 bức ảnh tĩnh của Mario **không thỏa tính Markov** (không biết Mario đang nhảy lên hay rơi xuống) → đó là lý do ta phải dùng **Frame Stack (4 ảnh)** để khôi phục thông tin vận tốc vào $s_t$.

### Q&A: Bảng $P$ ($P(s' \mid s, a)$) thực chất là gì?
- Là **bảng "luật chuyển trạng thái"**: *"Nếu đang ở trạng thái $s$ và bấm nút $a$, thì xác suất rơi sang trạng thái mới $s'$ là bao nhiêu?"*
- **Ví dụ thực tế (khi chia bins cho CartPole):** Cùng nằm trong bin `105` và bấm `Phải (1)` thử `10` lần: `7` lần sang bin `106`, `3` lần sang bin `116` → $\hat{P}(106 \mid 105, 1) = 0.7$, $\hat{P}(116 \mid 105, 1) = 0.3$ *(tổng xác suất luôn bằng `1.0`)*.
- **Vì sao CartPole vật lý xác định mà lại sinh ra xác suất lẻ?** Do gom nhiều giá trị liên tục (vd `x=0.11` và `x=0.19`) vào chung 1 bin nên cùng 1 `(bin, action)` có thể dẫn sang nhiều `next_bin` khác nhau.
- **Trong Python, bảng $P$ đơn giản là một `dict`:**
  ```python
  P = {
      (105, 1): {106: 0.7, 116: 0.3},  # Ở state 105 bấm Phải -> 70% sang 106, 30% sang 116
      (105, 0): {104: 0.8, 94: 0.2},   # Ở state 105 bấm Trái -> 80% sang 104, 20% sang 94
  }
  ```
- **Vai trò:** Dynamic Programming tra trực tiếp bảng $P$ để tính giá trị kỳ vọng của bước kế tiếp ($\sum_{s'} P(s' \mid s, a) V(s')$) mà không cần chơi thử lại game.

---

## 2. Có phải chỉ viết ra giấy lý thuyết để hiểu?

**Không chỉ để viết trên giấy.** Viết bộ $(S, A, P, R, \gamma)$ ra giấy là **bước thiết kế (blueprint)** trước khi code:
- Giúp chốt rõ bài toán: $S$ liên tục hay rời rạc? Có thiếu thông tin làm vi phạm Markov không? $R$ có phản ánh đúng mục tiêu chưa?
- Thiết kế MDP sai trên giấy (vd: thưởng nhầm hành vi hoặc state thiếu thông tin) thì thuật toán mạnh đến mấy train cũng hỏng.

---

## 3. Áp dụng MDP vào code như thế nào?

```mermaid
flowchart TD
    MDP["Mô hình hóa MDP: (S, A, P, R, γ)"] --> MB["Model-Based (Lab 1 Phase 2–3)\nRời rạc hóa S (bins) -> Ước lượng bảng P, R\n-> Chạy Dynamic Programming (VI / PI)"]
    MDP --> MF["Model-Free (Dự án Mario)\nĐịnh nghĩa S, A, R qua Gymnasium Wrappers\n-> Để DQN / PPO tự học không cần bảng P"]
```

1. **Hướng Model-Based (Lab 1 Phase 2 – 3 với CartPole):**
   - Biến $S$ liên tục thành hữu hạn bằng **chia bins** (State Discretization).
   - Thu thập samples $(s, a, r, s')$ rồi lưu thẳng thành cấu trúc dữ liệu (dict/bảng) cho $\hat{P}(s' \mid s, a)$ và $\hat{R}(s, a)$.
   - Nạp bảng $\hat{P}, \hat{R}$ vào **Value Iteration / Policy Iteration** để tính ra policy tối ưu $\pi^*(s)$.

2. **Hướng Model-Free (Dự án Mario với DQN / PPO):**
   - Không cần xây bảng $P$ (vì không gian ảnh quá khổng lồ).
   - Áp dụng MDP bằng cách **thiết kế môi trường Gymnasium**: chọn $S$ (Grayscale + Resize + FrameStack), chọn $A$ (`SIMPLE_MOVEMENT` 7 nút), chỉnh $R$ (Reward Shaping), và cấu hình `gamma`.

---

## 4. Áp dụng MDP để làm gì?

- **Chuyển 1 game thành bài toán tối ưu giải được:** Mục tiêu toán học rõ ràng là tìm policy $\pi^*$ tối đa hóa tổng thưởng chiết khấu kỳ vọng $\mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^t r_t\right]$.
- **Chọn đúng thuật toán ngay từ đầu:**
  - $S$ nhỏ, rời rạc, biết (hoặc ước lượng được) $P$ → **Dynamic Programming** (Lab 1).
  - $S$ lớn / liên tục / ảnh, không biết $P$ → **Deep RL (DQN, PPO)** (Mario).
- **Khoanh vùng debug khi AI học kém:** Kiểm tra lần lượt từng thành phần của MDP ($S$ thiếu thông tin? $A$ thừa nút vô ích? $R$ quá thưa? $\gamma$ chưa hợp lý?).

---

## 5. Tự viết code hay có thư viện hỗ trợ sẵn?

| Phần việc | Có thư viện hỗ trợ không? | Dùng gì thực tế? |
| :--- | :--- | :--- |
| **Hiện thực MDP (Môi trường $S, A, P, R$)** | **Có sẵn** | **`Gymnasium`** (`observation_space` = $S$, `action_space` = $A$, `step()` chạy $P$ & $R$). Muốn chỉnh $S, R$ thì bọc **Wrapper**. |
| **Rời rạc hóa & ước lượng $\hat{P}, \hat{R}$ (Lab 1 Phase 2)** | Tự viết ngắn bằng **`numpy`** | `np.linspace` + `np.digitize` chia bins; `dict`/`defaultdict` đếm `(s, a, s')`. |
| **Giải MDP bằng Dynamic Programming (Lab 1 Phase 3)** | Có `pymdptoolbox`, nhưng Lab nên **tự code `numpy`** | Vài chục dòng vòng lặp Value Iteration / Policy Iteration để hiểu bản chất. |
| **Giải MDP phức tạp / Game ảnh (Dự án Mario)** | **Có sẵn — rất mạnh** | **`Stable-Baselines3` (PPO, DQN)**, `CleanRL`, `RLlib` — cắm thẳng vào env Gymnasium, chỉ cần cấu hình `gamma` và hyperparameter. |

---

## 6. Q&A: Finite MDP & Dynamic Programming trên CartPole

### 1. Vì sao CartPole không phải MDP hữu hạn (Finite MDP)?
- **MDP hữu hạn** yêu cầu **cả tập trạng thái $S$ và tập hành động $A$ đều hữu hạn** (đếm được).
- Ở `CartPole-v1`, $A = \{0, 1\}$ hữu hạn, nhưng **$S \subset \mathbb{R}^4$ là liên tục** (4 biến số thực `float32`: `[x, v, angle, omega]`). Số trạng thái có thể xảy ra là **vô hạn** ($|S| = \infty$), nên đây là **Continuous-State MDP**, không phải Finite MDP.

### 2. Vì sao không thể áp dụng trực tiếp Dynamic Programming (DP)?
Nhìn công thức DP: $V(s) = \max_a \sum_{s' \in S} P(s' \mid s, a)\big[R(s, a) + \gamma V(s')\big]$ → có **2 rào cản trực tiếp**:
1. **Không gian trạng thái $S$ vô hạn:** DP cần lập bảng lưu $V(s)$ cho từng trạng thái và duyệt hết mọi $s \in S$, tính tổng $\sum_{s'}$ — không thể lập bảng hay lặp vô hạn trên tập liên tục.
2. **Không có sẵn bảng xác suất chuyển $P(s' \mid s, a)$:** DP là thuật toán **Model-Based** đòi hỏi biết tường minh $P$ và $R$, trong khi Gymnasium chỉ cung cấp simulator `env.step(a)` dạng hộp đen.

→ **Cách khắc phục (Phase 2):**
- Vượt rào cản 1 bằng **Rời rạc hóa trạng thái (chia bins)** để ép $|S|$ thành hữu hạn (Mục 4.2).
- Vượt rào cản 2 bằng **Lấy mẫu transitions $(s, a, r, s')$** để ước lượng bảng $\hat{P}$ và $\hat{R}$ (Mục 4.3).
