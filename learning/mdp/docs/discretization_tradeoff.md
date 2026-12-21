---
title: Discretization Trade-off — Fixed (500k) vs Proportional (50 × NB⁴)
doc_type: Experiment Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Đọc giải Trade-off Rời rạc hóa (`NB ∈ {4, 6, 8, 10, 14, 18}`)

So sánh thực nghiệm pipeline **Discretization → Sampling → Sparse MDP (`P[a], R[a]`) → Value Iteration → Eval thật (`100` episodes)** trên `CartPole-v1` dưới 2 chế độ dữ liệu: **cố định `500k` mẫu** vs **tỉ lệ `50 × NB⁴` mẫu** (`25` mẫu / cặp `(s, a)`).

---

## 1. Thiết lập thí nghiệm

- **State space rời rạc:** `NB⁴` trạng thái thường (`x ∈ [-2.4, 2.4]`, `v ∈ [-3, 3]`, `θ ∈ [-12°, 12°]`, `ω ∈ [-3, 3]`) + `1` trạng thái hấp thụ `TERM = NB⁴` (`V[TERM] = 0`).
- **Lấy mẫu & giải DP:** Lấy mẫu đồng đều trên hộp `bounds` bước qua động lực học `CartPole-v1` chính xác, dựng ma trận thưa `scipy.sparse.csr_matrix` và giải Value Iteration (`γ = 0.99`, `tol = 1e-4`, `max_iter = 1000`).
- **Đánh giá cuối cùng:** Chạy `100` episodes trên `gym.make("CartPole-v1")` thật với cùng tập `100` seed cố định (`10000..10099`) cho mọi cấu hình.

---

## 2. Kết quả thực nghiệm

### Chế độ 1 — Sample cố định (`N = 500,000`)

| `NB` | Số state (`NB⁴`) | Mẫu / `(s, a)` | Bộ nhớ (`∑ P[a].nnz`) | Thời gian VI | Coverage | Mean Return (`± std`) | `% đạt 500` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4` | `256` | `976.56` | `4,250` | `0.008s` | `100.00%` | `206.67 ± 38.7` | `0.0%` |
| `6` | `1,296` | `192.90` | `22,514` | `0.025s` | `100.00%` | `210.77 ± 36.6` | `0.0%` |
| `8` | `4,096` | `61.04` | `64,798` | `0.094s` | `100.00%` | `235.86 ± 34.6` | `0.0%` |
| `10` | `10,000` | `25.00` | `133,720` | `0.271s` | `100.00%` | `411.01 ± 95.6` | `36.0%` |
| **`14`** | **`38,416`** | **`6.51`** | **`296,125`** | **`1.166s`** | **`99.85%`** | **`471.68 ± 73.4`** | **`83.0%`** |
| `18` | `104,976` | `2.38` | `379,849` | `3.203s` | `90.73%` | `241.00 ± 140.0` | `7.0%` |

### Chế độ 2 — Sample tỉ lệ theo số state (`N = 50 × NB⁴`, luôn `25.00` mẫu / `(s, a)`)

| `NB` | Số state (`NB⁴`) | Tổng mẫu (`N`) | Bộ nhớ (`∑ P[a].nnz`) | Thời gian VI | Coverage | Mean Return (`± std`) | `% đạt 500` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4` | `256` | `12,800` | `2,365` | `0.012s` | `100.00%` | `206.73 ± 38.7` | `0.0%` |
| `6` | `1,296` | `64,800` | `14,816` | `0.030s` | `100.00%` | `210.38 ± 37.0` | `0.0%` |
| `8` | `4,096` | `204,800` | `51,077` | `0.099s` | `100.00%` | `221.32 ± 49.3` | `1.0%` |
| `10` | `10,000` | `500,000` | `133,720` | `0.305s` | `100.00%` | `411.01 ± 95.6` | `36.0%` |
| **`14`** | **`38,416`** | **`1,920,800`** | **`551,069`** | **`1.149s`** | **`100.00%`** | **`492.61 ± 33.5`** | **`92.0%`** |
| `18` | `104,976` | `5,248,800` | `1,349,925` | `4.772s` | `100.00%` | `500.00 ± 0.0` | `100.0%` |

![Discretization Trade-off: Fixed (500k) vs Proportional (50 × NB⁴)](../outputs/mdp_discretization_tradeoff/discretization_tradeoff.png)

---

## 3. Đọc giải ngắn gọn (3 kết luận cốt lõi)

1. **`NB` nhỏ (`4 – 8`) bị nghẽn bởi sai số rời rạc hóa (Discretization Bias), không phải thiếu dữ liệu:**
   - Tại `NB = 4`, dù chế độ Fixed dùng gấp **`39×` số mẫu** (`500k` vs `12.8k`, `976.6` vs `25` mẫu/`(s,a)`), mean return vẫn y hệt (`206.67` vs `206.73`, `0%` đạt `500`). Ô chia quá thô làm gom nhầm nhiều trạng thái khác nhau vào cùng bin (aliasing).
2. **`NB` lớn (`14 → 18`) chứng minh bottleneck thật sự là dữ liệu, không chỉ là tính toán:**
   - Với **Fixed `500k`**, tăng `NB` từ `14` lên `18` đẩy chi phí VI tăng gần `3×` (`1.17s → 3.20s`) nhưng mật độ mẫu rơi xuống `2.38 mẫu/(s,a)` và `Coverage` tụt còn `90.73%` (`~19,465` cặp `(s,a)` trống). Mô hình $\hat{P}$ quá nhiễu khiến return **sập từ `471.68` (`83%`) xuống `241.00` (`7%`)**.
   - Với **Proportional `50 × NB⁴`**, chỉ cần giữ mật độ dữ liệu đủ (`25 mẫu/(s,a)`, `Coverage = 100%`), return không hề giảm mà tiến thẳng lên **`492.61` (`92%`)** ở `NB = 14` và đạt tuyệt đối **`500.00 ± 0.0` (`100%`)** ở `NB = 18`.
   - **Kết luận:** *"Nhiều bins → chính xác hơn"* chỉ đúng khi **dữ liệu tăng theo $O(NB^d)$**; nếu cố định dữ liệu, tăng bins quá mức sẽ tự làm hỏng model vì thiếu mẫu trên từng ô.
3. **Điểm "khuỷu tay" hợp lý là `NB = 14` (`S = 38,416`):**
   - Dưới ngân sách cố định `500k`: `NB = 14` là **điểm tối ưu duy nhất (`471.68`, `83%` đạt `500`)** ngay trước khi hiệu năng gãy mạnh ở `NB = 18`.
   - Dưới ngân sách tỉ lệ `50 × NB⁴`: `NB = 14` đã đạt **`98.5%` điểm trần (`492.61`, `92%` đạt `500`)**, trong khi tiết kiệm so với `NB = 18` tới **`2.73×` số mẫu** (`1.92M` vs `5.25M`), **`2.45×` bộ nhớ `nnz`** (`551k` vs `1.35M`), và **`4.15×` thời gian VI** (`1.15s` vs `4.77s`).

---

## 4. Tái lập & Artifacts

```powershell
python learning/mdp/scripts/mdp_discretization_tradeoff.py
python -m unittest discover -s test -p "test_*.py" -v
```

- **Core tái sử dụng:** [`src/rl/discretizer.py`](../../../src/rl/discretizer.py) · [`src/rl/tabular_mdp.py`](../../../src/rl/tabular_mdp.py) · [`src/evaluation/visualization.py`](../../../src/evaluation/visualization.py)
- **Script & dữ liệu gốc:** [`mdp_discretization_tradeoff.py`](../scripts/mdp_discretization_tradeoff.py) · [`tradeoff_results.csv`](../outputs/mdp_discretization_tradeoff/tradeoff_results.csv) · [`tradeoff_summary.json`](../outputs/mdp_discretization_tradeoff/tradeoff_summary.json) · [`discretization_tradeoff.png`](../outputs/mdp_discretization_tradeoff/discretization_tradeoff.png)
