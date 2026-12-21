---
title: Lab 1 — Báo cáo Nghiệm thu Phase 2 (Mục 4.1 – 4.3: Model-Based MDP từ Samples)
doc_type: Lab Acceptance Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 1.3.0
status: approved
---

# LAB 1 — BÁO CÁO NGHIỆM THU PHASE 2 (PHẦN I: DỰNG MODEL-BASED MDP TỪ SAMPLES)

> **Đề bài:** [`REQUIREMENT.md`](REQUIREMENT.md) · **Tiếp nối:** [`PHASE1.md`](PHASE1.md) · **Phạm vi:** Mục 4.1 (Mô hình hóa MDP), Mục 4.2 (Rời rạc hóa), Mục 4.3 (Ước lượng $\hat{P}, \hat{R}$ từ samples). **Không học policy, không chạy DP/VI ở báo cáo này** *(để Phase 3)*.

---

## 1. Mục tiêu & Đặc tả MDP (Mục 4.1 – 4.2)

Dựng mô hình môi trường $(\hat{P}, \hat{R})$ từ tập transitions của `CartPole-v1` (đáp ứng đủ 3 điều kiện Model-Based từ sample: có khung MDP $(S, A, R, \gamma)$, có dữ liệu transitions từ môi trường, và ước lượng $(\hat{P}, \hat{R})$ mà chưa học policy), từ đó trả lời 2 câu hỏi của Mục 4.3: **cần bao nhiêu sample** (Q1) và **model ước lượng có chính xác không** (Q2).

- **Vì sao `CartPole-v1` không phải MDP hữu hạn & chưa thể áp dụng DP trực tiếp (Mục 4.1)?**
  State $s = [x, \dot{x}, \theta, \dot{\theta}] \in \mathbb{R}^4$ là không gian **liên tục** (vô hạn trạng thái), còn các thuật toán DP bảng (Value/Policy Iteration) yêu cầu duyệt hữu hạn toàn bộ $s \in S$ và cần sẵn bảng xác suất chuyển trạng thái $P(s' \mid s, a)$ (vốn ẩn trong bộ mô phỏng).
- **Rời rạc hóa (Mục 4.2):** Chia mỗi chiều thành $NB$ bins (đánh số từ `0`) và nén mixed-radix (`np.ravel_multi_index`) thành $NB^4$ trạng thái thường `0 .. NB⁴ - 1`, cộng thêm 1 trạng thái hấp thụ `TERM = NB⁴` (khi `terminated=True`).

---

## 2. Cấu hình thí nghiệm

| Mục | Giá trị |
| :--- | :--- |
| **`n_bins (NB)`** | `4, 6, 8, 10, 14, 18` |
| **Số sample (`N`)** | `500,000` cố định cho bảng chính; cắt tiền tố `10k, 50k, 100k, 250k, 500k` cho Q1 |
| **Cách lấy mẫu** | Đồng đều trên hộp `bounds` (`--sampling uniform`, CLI hỗ trợ cả `rollout`), $a \sim \text{Uniform}(\{0, 1\})$ |
| **Bounds** | $x \in [-2.4, 2.4]$, $\dot{x} \in [-3, 3]$, $\theta \in [-12^\circ, 12^\circ]$ (`±0.2094 rad`), $\dot{\theta} \in [-3, 3]$ |
| **Không gian state** | $NB^4$ state thường + `1 TERM` (hấp thụ); Action $A = \{0, 1\}$; $\gamma = 0.99$ *(chưa chạy DP)* |
| **Seed & Phiên bản** | `seed = 42` · `gymnasium 1.4.0` · `numpy 2.5.1` · `scipy 1.18.0` · `git commit = d7a57344` |
| **Sanity check raw** | `r == 1.0` (`100%`), `0` giá trị `NaN/Inf`, `0%` out-of-bounds, `terminated = 38,599 / 500,000` (`7.72%`) |

---

## 3. Dataset raw & Quy trình ước lượng

1. **Thu & lưu raw 1 lần làm dataset chung nhóm:** Sinh `500,000` transitions liên tục `(s, a, r, s', terminated)` bằng động lực học `CartPole-v1` (đã kiểm chứng khớp `gym.make("CartPole-v1")` sai số `< 1e-6`), lưu nén tại `data/raw/cartpole_500k.npz` (**`14.43 MB`**, bị chặn bởi `.gitignore` để chia sẻ qua Drive, **không commit git**), kèm [`cartpole_500k.meta.json`](../../../data/raw/cartpole_500k.meta.json) và [`cartpole_500k.sha256`](../../../data/raw/cartpole_500k.sha256) (`ba5e0a7e938df3cf...`).
2. **Digitize & đếm theo từng `NB`:** Đọc `N` dòng đầu từ cùng file raw (không cần sinh lại), ánh xạ `s, s'` sang chỉ số rời rạc (`terminated=True → TERM`), rồi ước lượng đúng theo công thức đề bài:

$$\hat{P}(s' \mid s, a) = \frac{\text{count}(s, a, s')}{\text{count}(s, a)}, \qquad \hat{R}(s, a) = \frac{1}{\text{count}(s, a)} \sum r$$

*(Ký hiệu $\hat{P}(s' \mid s, a)$ là xác suất chuyển sang $s'$, không đưa $r$ vào ngoặc; $r$ là đại lượng quan sát được, trên `CartPole-v1` luôn bằng `+1` nên $\hat{R}(s, a) = 1.000$ trên mọi cặp đã thăm).*

---

## 4. Artifact nhẹ đã lưu (`labs/lab1/outputs/phase2/`, tổng `2.68 MB`)

- Cho từng `NB ∈ {4, 6, 8, 10, 14, 18}` trong `outputs/phase2/nb_{NB}/`:
  - `counts_a0.npz`, `counts_a1.npz` (ma trận đếm thưa CSR)
  - `n_sa.npz` (mảng `n[s, a]` kiểu `int32` nén)
  - `metrics.json` (thống kê đầy đủ của riêng `NB` đó, gồm cả `nnz`, `Cov ≥ 10`, `W1`, `KS`)
- Tổng hợp chung: [`summary.csv`](../outputs/phase2/summary.csv) (6 dòng `N = 500k`), [`coverage_grid.csv`](../outputs/phase2/coverage_grid.csv) (30 dòng `NB × N`), [`q1_coverage_vs_lambda.png`](../outputs/phase2/q1_coverage_vs_lambda.png), [`q2_model_vs_real_dist.png`](../outputs/phase2/q2_model_vs_real_dist.png).

### 4.1. Bảng $\hat{P}(s' \mid s, a)$ & $\hat{R}(s, a)$ lưu thế nào, tra cứu ra sao? (Ví dụ thật từ `nb_10`)

- **Cách lưu:** Thay vì lưu bảng đặc `10,001 × 10,001` (phần lớn là số `0`), ta lưu **ma trận đếm thưa CSR** tại [`nb_10/counts_a0.npz`](../outputs/phase2/nb_10/counts_a0.npz) (`a = 0`) và [`nb_10/counts_a1.npz`](../outputs/phase2/nb_10/counts_a1.npz) (`a = 1`), trong đó **hàng = `s`, cột = `s'` (`10000` là `TERM`), giá trị = `count(s, a, s')`**. Khi tra cứu chỉ cần chia hàng `s` cho tổng hàng `count(s, a)` (cũng lưu sẵn ở [`nb_10/n_sa.npz`](../outputs/phase2/nb_10/n_sa.npz)) là ra ngay $\hat{P}(\cdot \mid s, a)$; còn $\hat{R}(s, a) = 1.0$ cho mọi cặp đã thăm (`r_hat_min = r_hat_mean = r_hat_max = 1.0` trong [`nb_10/metrics.json`](../outputs/phase2/nb_10/metrics.json)).
- **Trích dữ liệu thật từ `nb_10` (`S = 10,000`, `TERM = 10000`):**

| Trạng thái xuất phát `s` (bin) | Action `a` | `count(s, a)` | Phân phối ước lượng $\hat{P}(s' \mid s, a)$ (`s': count/tổng = %`) | $\hat{R}(s, a)$ |
| :--- | :---: | :---: | :--- | :---: |
| `5555` `(5,5,5,5)` *(gần tâm)* | `0` (Trái) | `25` | `5555`: `11/25 (44.0%)`, `5556`: `8/25 (32.0%)`, `5455`: `2/25 (8.0%)`, `5456`: `2/25 (8.0%)`, `5466`: `1/25 (4.0%)`, `5566`: `1/25 (4.0%)` | `+1.0` |
| `5555` `(5,5,5,5)` *(gần tâm)* | `1` (Phải) | `22` | `5554`: `7/22 (31.8%)`, `5555`: `7/22 (31.8%)`, `5655`: `5/22 (22.7%)`, `5565`: `1/22 (4.5%)`, `5654`: `1/22 (4.5%)`, `5665`: `1/22 (4.5%)` | `+1.0` |
| `5595` `(5,5,9,5)` *(sát biên `+12°`)* | `0` (Trái) | `24` | `5596`: `8/24 (33.3%)`, `5595`: `5/24 (20.8%)`, **`TERM (10000)`: `5/24 (20.8%)`**, `5495`: `3/24 (12.5%)`, `5496`: `3/24 (12.5%)` | `+1.0` |

*(Nhận xét nhanh: ở `5555`, bấm Trái `a=0` làm vận tốc góc tăng sang bin `6` (`5556`: `32%`), còn bấm Phải `a=1` kéo vận tốc góc giảm về bin `4` (`5554`: `31.8%`); ở state sát biên `5595`, có tới `20.8%` xác suất đổ gậy sang `TERM`.)*

- **Đoạn code dò trực tiếp bất kỳ hàng `(s, a)` nào từ file đã lưu:**
  ```python
  from scipy import sparse

  c0 = sparse.load_npz("labs/lab1/outputs/phase2/nb_10/counts_a0.npz")
  row = c0.getrow(5555)  # tra state s = 5555 (bin 5,5,5,5) với action a = 0
  probs = {
      ("TERM" if int(s2) == 10000 else int(s2)): round(float(cnt / row.sum()), 4)
      for s2, cnt in zip(row.indices, row.data)
  }
  print(probs)  # {5455: 0.08, 5456: 0.08, 5466: 0.04, 5555: 0.44, 5556: 0.32, 5566: 0.04}
  ```

---

## 5. Bảng thống kê 6 mức `NB` tại `N = 500,000`

> **Mốc Env thật cho Q2 (`10,000` episodes, `seed = 42`, cùng cỡ mẫu với model):** độ dài episode Random Policy = **`22.3 ± 11.9`** (`SE = 0.12`, `median = 19.0`). Mô phỏng trong $\hat{P}$ chạy **`10,000` episodes** (`SE ≈ 0.07–0.11`, không Bellman, không $V$).

| `NB` | `S = NB⁴` | $\lambda$ (`mẫu/(s,a)`) | Coverage | `n_min (SE_worst)` | Model `mean ± std` (`10k` ep) | `unseen stop` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4` | `256` | `976.6` | `100.00%` | `879 (0.017)` | `13.5 ± 9.4` | `0.0%` |
| `6` | `1,296` | `192.9` | `100.00%` | `146 (0.041)` | `15.4 ± 9.8` | `0.0%` |
| `8` | `4,096` | `61.0` | `100.00%` | `33 (0.087)` | `16.8 ± 10.2` | `0.0%` |
| **`10`** | **`10,000`** | **`25.0`** | **`100.00%`** | **`9 (0.167)`** | **`17.5 ± 10.3`** | **`0.0%`** |
| **`14`** | **`38,416`** | **`6.5`** | **`99.86%`** | **`0 (N/A)`** | **`19.1 ± 10.9`** | **`1.2%`** |
| `18` | `104,976` | `2.4` | `90.75%` | `0 (N/A)` | `9.0 ± 6.8` | `81.8%` |

*(Ghi chú: bảng giữ 7 cột trọng tâm phục vụ trực tiếp Q1 và Q2; các cột phụ như `nnz`, `Cov ≥ 10`, `SE_mean`, `W1`, `KS` vẫn được lưu đầy đủ trong [`summary.csv`](../outputs/phase2/summary.csv)).*

---

## 6. Trả lời Q1, Q2 & Chốt `NB` cho Phase 3

### Q1 — Cần bao nhiêu samples để ước lượng tốt?

![Q1: Coverage vs lambda across NB and N](../outputs/phase2/q1_coverage_vs_lambda.png)

- **Kiểm định quy luật $\lambda = N / (2 \times NB^4)$:** Toàn bộ 30 điểm đo (`6 NB × 5 N`) bám khít đường lý thuyết $1 - e^{-\lambda}$ (chênh lệch thực đo vs lý thuyết `< 0.02%`) — vừa chứng minh pipeline đúng, vừa cho phép đọc thẳng ngưỡng $\lambda$ cần thiết.
- **Ngưỡng mẫu cần thiết:**
  - Để **độ phủ gần 100%** ($\text{Coverage} \ge 99.3\%$): cần **$\lambda \ge 5$** (tức $N \ge 10 \times NB^4$).
  - Để **không còn ô trống và mật độ ổn định trên toàn lưới** (`Coverage = 100%`, `n_min > 0`): cần **$\lambda \ge 25$** (tức $N \ge 50 \times NB^4$).
- **2 lưu ý quan trọng từ bảng:**
  1. **Với `500k` mẫu, chỉ `NB ≤ 10` đạt được $\lambda \ge 25$.** Ở `NB = 14` chỉ đạt $\lambda = 6.5$ (`n_min = 0`), còn **`NB = 18` chỉ đạt $\lambda = 2.4$** (`Coverage = 90.75%`; muốn đạt $\lambda = 25$ cho `NB = 18` cần $50 \times 18^4 \approx \mathbf{5.25\text{ triệu}}$ mẫu).
  2. **$\lambda$ chỉ là trung bình, cần nhìn cột `n_min (SE_worst)` làm mốc an toàn:** Tại `NB = 10` ($\lambda = 25$), vẫn tồn tại ô chỉ có **`n_min = 9` mẫu** → `SE_worst = 0.5 / √9 = 0.167`. Để kéo `SE_worst < 0.10` trên mọi cặp `(s, a)` cần `n_min ≥ 25`, tương ứng $\lambda \gtrsim 60$ (như `NB = 8` ở `500k` có `n_min = 33`, `SE_worst = 0.087`, hoặc cần `~1.2M` mẫu cho `NB = 10`).

### Q2 — Model ước lượng $(\hat{P}, \hat{R})$ có chính xác không?

![Q2: Random Policy Episode Length Distribution — Model vs Real](../outputs/phase2/q2_model_vs_real_dist.png)

- **Kết luận:** **Chỉ là xấp xỉ, KHÔNG chính xác tuyệt đối.**
  - **$\hat{R}(s, a)$:** Chính xác tuyệt đối (`1.000` trên mọi cặp đã thăm) vì `CartPole-v1` luôn thưởng `+1` ở mọi bước.
  - **$\hat{P}(s' \mid s, a)$:** So sánh phân phối độ dài episode (`10,000` ep trong $\hat{P}$ vs `10,000` ep thật **`22.3 ± 11.9`**, cùng `SE ≈ 0.1`) cho thấy 2 nguồn sai số đối nghịch:
    1. **Discretization error (aliasing — ô quá thô ở `NB = 4..10`):** Dù `Coverage = 100%` và `unseen stop = 0.0%`, mô hình vẫn chết sớm hơn thật (`NB = 4`: `13.5 ± 9.4`, kém thật `~8.7` bước). Khi tăng độ mịn `NB = 4 → 6 → 8 → 10 → 14`, phân phối mô phỏng tiến sát phân phối thật (`Model mean`: `13.5 → 15.4 → 16.8 → 17.5 → 19.1`, chỉ còn lệch `~3.1` bước ở `NB = 14`). Nguyên nhân: ô thô trộn trạng thái gần tâm (`|θ| < 3°, |ω| < 0.05`) với các trạng thái có vận tốc lớn trong cùng bin, khiến trạng thái trong model bị đẩy ra biên nhanh hơn thực tế.
    2. **Sampling error (thiếu mẫu ở `NB = 18`):** Dù `Coverage` từng bước là `90.75%`, xác suất sống trọn ~20 bước không vấp ô trống chỉ còn $\approx 0.9075^{20} \approx 14\%$ → **`81.8%` episode mô phỏng bị dừng sớm do `unseen`**, làm phân phối sập xuống **`9.0 ± 6.8`**.

### Chốt `NB` mang sang Phase 3 (Dynamic Programming)

- **Với ngân sách cố định `500k` mẫu:**
  - **`NB = 10`** (`S = 10,000`, `λ = 25.0`, `Coverage = 100%`, `n_min = 9`, `unseen stop = 0.0%`): mốc **chuẩn an toàn** không có ô trống để chạy Value/Policy Iteration ở Phase 3.
  - **`NB = 14`** (`S = 38,416`, `λ = 6.5`, `Coverage = 99.86%`, `Model = 19.1 ± 10.9` sát phân phối thật nhất trong 6 mức, `unseen stop = 1.2%`): **ứng viên độ mịn cao hơn** đáng so sánh song song ở Phase 3.
  - **Loại `NB = 18` ở mức `500k`** vì `unseen stop = 81.8%` (chỉ khả thi nếu tăng dữ liệu lên `~5.25M`).

---

## 7. Giới hạn

1. **Phạm vi phép thử Q2 (Random Policy):** Random policy chỉ dao động quanh tâm và chết sớm (`~22` bước), nên phép thử này **chưa chứng minh $\hat{P}$ đúng ở vùng trạng thái mà một policy tốt sẽ đi qua** (giữ gậy tới `500` bước, xe di chuyển rộng) — phần kiểm chứng policy thật thuộc Phase 3 (Mục 4.4–4.5).
2. **Phân phối lấy mẫu & 1 seed:** Dataset dùng lấy mẫu đồng đều trên hộp `bounds` với 1 seed cố định (`seed = 42`), khác với phân phối trạng thái on-policy của agent thật.
3. **Aliasing quanh trạng thái khởi tạo:** Chia lưới đều vẫn còn khoảng lệch giữa `Model (19.1)` và `Real (22.3)` ngay tại `NB = 14` do vùng khởi tạo `[-0.05, 0.05]^4` rất hẹp so với tổng hộp `bounds`.

---

## 8. Tái lập

```powershell
python labs/lab1/scripts/phase2_model_audit.py --sampling uniform --seed 42
python -m unittest discover -s test -p "test_*.py" -v
```

- Script: [`labs/lab1/scripts/phase2_model_audit.py`](../scripts/phase2_model_audit.py) · Core: [`src/rl/discretizer.py`](../../../src/rl/discretizer.py), [`src/rl/model_audit.py`](../../../src/rl/model_audit.py), [`src/evaluation/visualization.py`](../../../src/evaluation/visualization.py).

---

## PHỤ LỤC

### A. Lý thuyết Metrics

- **$\lambda$ (`mẫu/(s,a)`):** Số transition trung bình trên mỗi cặp $(s, a)$ trong toàn lưới ($\lambda = N / (2 \times NB^4)$). $\lambda$ càng lớn thì ước lượng $\hat{P}$ càng ít nhiễu.
- **Coverage & đường lý thuyết $1 - e^{-\lambda}$:** Tỷ lệ `%` cặp $(s, a)$ có ít nhất `1` mẫu ($n \ge 1$). Với lấy mẫu đồng đều, số mẫu mỗi cặp xấp xỉ $\text{Poisson}(\lambda)$ nên xác suất có mẫu là $1 - e^{-\lambda}$; càng gần `100%` càng ít điểm mù.
- **`n_min` & `SE_worst`:** `n_min` là số mẫu của cặp $(s, a)$ ít dữ liệu nhất trong toàn lưới; $\text{SE}_{\text{worst}} = 0.5 / \sqrt{n_{\min}}$ là sai số chuẩn tệ nhất của xác suất $\hat{p}$ tại ô yếu nhất (`SE_worst` càng nhỏ càng an toàn; bằng `N/A` khi còn ô trống `n_min = 0`).
- **Model `mean ± std` (`10k` ep) vs Real (`10k` ep):** Trung bình và độ lệch chuẩn độ dài episode khi chạy Random Policy `10,000` ván trên môi trường thật và `10,000` ván mô phỏng trong $\hat{P}$ (kèm sai số trung bình $\text{SE} = \text{std}/\sqrt{n} \approx 0.1$ và histogram `% số ván`). Phân phối càng chồng khít nhau thì $\hat{P}$ càng tái tạo sát động lực học thật.
- **`unseen stop`:** Tỷ lệ `%` episode mô phỏng trong $\hat{P}$ phải dừng sớm vì rơi vào cặp $(s, a)$ chưa từng có mẫu (`n = 0`). Càng gần `0%` càng tốt.

### B. Thuật ngữ

- **`TERM`:** Trạng thái hấp thụ đại diện cho điều kiện kết thúc thất bại (`terminated=True`, khi `|x| > 2.4` hoặc `|θ| > 12°`), được gán chỉ số `NB⁴` (ngoài `0 .. NB⁴ - 1`) với $V(\text{TERM}) = 0$ khi sang Phase 3.
- **`nnz`:** Số phần tử khác `0` (*number of non-zeros*) trong các ma trận chuyển trạng thái thưa $\sum_a P[a].\text{nnz}$ — thước đo trực tiếp bộ nhớ thực tế của bảng $\hat{P}$.
- **`sweep`:** Một lượt duyệt quét toàn bộ không gian trạng thái $S$ (cập nhật $V(s)$ cho mọi $s \in S$ một lần trong Value Iteration / Policy Evaluation ở Phase 3).
- **`return`:** Tổng phần thưởng tích lũy trong một episode ($G = \sum_t r_t$); với `CartPole-v1` ($r_t = +1$), `return` bằng đúng độ dài episode (tối đa `500`).
- **`mẫu/(s,a)` ($\lambda$):** Số lượng mẫu transition trung bình thu được trên mỗi cặp trạng thái–hành động $(s, a)$, quyết định trực tiếp độ phủ (`Coverage`) và độ tin cậy thống kê của $\hat{P}(s' \mid s, a)$.
