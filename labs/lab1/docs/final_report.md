---
title: Lab 1 — Báo cáo Tổng hợp Trả lời Câu hỏi (Final Report)
doc_type: Final Lab Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-16
updated: 2026-12-16
version: 1.1.0
status: approved
---

# LAB 1 — BÁO CÁO TỔNG HỢP: NỀN TẢNG REINFORCEMENT LEARNING

> **Tổng hợp trả lời toàn bộ câu hỏi của [`REQUIREMENT.md`](REQUIREMENT.md)** · **Chi tiết kỹ thuật từng phase:** [`PHASE1.md`](PHASE1.md) · [`PHASE2.md`](PHASE2.md) · [`PHASE3.md`](PHASE3.md)

---

## 1. Cài đặt thư viện

Các thư viện bắt buộc và phụ trợ đã cài đặt, kiểm chứng chạy ổn định trên `Python 3.13.14` (`Windows 11`):

| Thư viện | Phiên bản | Vai trò |
| :--- | :---: | :--- |
| `gymnasium` | `1.4.0` | Môi trường `CartPole-v1` và `MountainCar-v0` |
| `numpy` | `2.5.1` | Xử lý mảng trạng thái, rời rạc hóa, tính toán vector |
| `matplotlib` | `3.11.0` | Vẽ learning curve, phân phối, hội tụ, heatmap V<sup>*</sup> / π<sup>*</sup> |
| `scipy` | `1.18.0` | Ma trận thưa CSR và giải hệ tuyến tính `spsolve` cho DP |
| `psutil` / `pygame` | `7.2.2` / `2.6.1` | Đo Peak RSS thật của subprocess / hiển thị môi trường |

---

## 2. Làm quen môi trường `CartPole-v1` và `MountainCar-v0`

### Thông số thực tế ghi nhận từ Gymnasium

| Thành phần | `CartPole-v1` | `MountainCar-v0` |
| :--- | :--- | :--- |
| **Observation space** | `Box([-4.8, -inf, -0.4189, -inf], [4.8, inf, 0.4189, inf], (4,), float32)` | `Box([-1.2, -0.07], [0.6, 0.07], (2,), float32)` |
| **Các biến trạng thái** | `[x, ẋ, θ, θ̇]` (vị trí xe, vận tốc xe, góc gậy, vận tốc góc) | `[position, velocity]` (vị trí xe, vận tốc xe) |
| **Action space** | `Discrete(2)`: `{0: Đẩy trái, 1: Đẩy phải}` | `Discrete(3)`: `{0: Đẩy trái, 1: Không nhấn, 2: Đẩy phải}` |
| **Reward / bước** | `+1.0` mỗi bước chưa kết thúc | `-1.0` mỗi bước chưa lên tới cờ |
| **Giới hạn bước (`truncated`)** | `500` bước | `200` bước |
| **Điều kiện dừng (`terminated`)** | `|x| > 2.4` hoặc `|θ| > 0.2095 rad (±12°)` | `position >= 0.5` (xe lên tới đỉnh cờ) |

**Video demo HUD:**
- **CartPole-v1 (terminated / no truncate):** Demo: [`../media/video/cart_poly_no_truncate.mp4`](../media/video/cart_poly_no_truncate.mp4)
- **CartPole-v1 (truncate tại 500 bước):** Demo: [`../media/video/cart_poly_truncate.mp4`](../media/video/cart_poly_truncate.mp4)
- **MountainCar-v0 (truncate & no truncate):** Demo: [`../media/video/mountain_car_truncate.mp4`](../media/video/mountain_car_truncate.mp4) *(riêng MountainCar: `no truncate = truncate` vì dễ nhìn)*

### Trả lời các câu hỏi Mục 2

1. **Observation có bao nhiêu chiều?**
   - `CartPole-v1`: **4 chiều** (ℝ<sup>4</sup>, `shape=(4,)`): vị trí xe *x*, vận tốc xe *ẋ*, góc nghiêng gậy *θ*, vận tốc góc *θ̇*.
   - `MountainCar-v0`: **2 chiều** (ℝ<sup>2</sup>, `shape=(2,)`): vị trí xe và vận tốc xe.
2. **State space là liên tục hay rời rạc?**
   - **Liên tục (Continuous)** ở cả hai môi trường (`Box(..., float32)`). Do quan sát đầy đủ trạng thái vật lý nên `State == Observation`.
3. **Action space là rời rạc hay liên tục?**
   - **Rời rạc (Discrete)**: `CartPole-v1` có 2 hành động (`Discrete(2)`), `MountainCar-v0` có 3 hành động (`Discrete(3)`).
4. **Reward được tính như thế nào?**
   - `CartPole-v1`: thưởng **`+1.0`** mỗi bước duy trì cân bằng (tổng reward = số bước sống sót, tối đa **`500.0`**).
   - `MountainCar-v0`: phạt **`-1.0`** mỗi bước cho đến khi đạt `position >= 0.5` (thưởng thưa, tối thiểu **`-200.0`**).
5. **Khi nào episode kết thúc?**
   - Khi `terminated or truncated`:
     - `CartPole-v1`: xe ra khỏi biên `|x| > 2.4`, gậy nghiêng quá `±12°` (`terminated`), hoặc sống sót đủ `500` bước (`truncated`).
     - `MountainCar-v0`: xe chạm cờ `position >= 0.5` (`terminated`), hoặc hết `200` bước chưa tới đích (`truncated`).

---

## 3. Random Agent & Quy trình RL (`CartPole-v1` và `MountainCar-v0`)

### Kết quả thực nghiệm (`200 episodes`, `seed = 42`, cửa sổ trung bình trượt `window = 20`)

| Chỉ số | `CartPole-v1` | `MountainCar-v0` |
| :--- | :---: | :---: |
| **Reward trung bình ± std (`200 ep`)** | **`23.76 ± 14.05`** *(mở rộng `10,000 ep`: `22.26 ± 11.92`)* | **`-200.00 ± 0.00`** |
| **Min / Max reward** | `9` / `91` *(mục tiêu: `500`)* | `-200` / `-200` *(thắng: `> -200`)* |
| **Trung bình nửa đầu / nửa sau (`100 ep` mỗi nửa)** | `25.22` → `22.31` | `-200.00` → `-200.00` |
| **Tỷ lệ đạt mục tiêu** | `0 / 200` (`0%`) | `0 / 200` (`0%`) |

![CartPole-v1 Random Agent Learning Curve](../outputs/phase1/random_agent_learning_curve.png)

![MountainCar-v0 Random Agent Learning Curve](../outputs/phase1/random_agent_mountaincar_v0_learning_curve.png)

### Trả lời các câu hỏi Mục 3

1. **Reward trung bình của Random Agent là bao nhiêu?**
   - `CartPole-v1`: **`23.76 ± 14.05`** trên `200` episodes (và **`22.26 ± 11.92`** khi đo chuẩn trên `10,000` episodes, chỉ đạt ~`4.5%` mức tối đa `500`).
   - `MountainCar-v0`: **`-200.00 ± 0.00`** (thất bại `100%` số ván, chưa lần nào lên tới đích).
2. **Có xu hướng tăng theo thời gian không?**
   - **Không.** Trên `CartPole-v1`, nửa sau (`22.31`) không cao hơn nửa đầu (`25.22`), đường trung bình trượt chỉ dao động ngang quanh `~23`. Trên `MountainCar-v0`, đường cong phẳng tuyệt đối tại `-200.00`.
3. **Random Agent có hội tụ không?**
   - **Không hội tụ về chính sách tối ưu** vì agent không học và không cải thiện hành vi. Giá trị trung bình tích lũy chỉ **hội tụ thống kê** (theo Luật số lớn) về kỳ vọng cố định của hành động ngẫu nhiên.
4. **Vì sao cần một Policy học được?**
   - Random Agent bỏ qua hoàn toàn trạng thái quan sát *s* và tín hiệu thưởng *r*. Một policy học được π(a | s) biết phản ứng đúng theo trạng thái (đẩy xe đón hướng gậy nghiêng ở `CartPole-v1`, phối hợp chuỗi đẩy trái–phải tích đà ở `MountainCar-v0`) để tối đa hóa reward dài hạn.

---

## 4. MDP & Dynamic Programming cho `CartPole-v1`

### 4.1. Mô hình hóa CartPole dưới dạng MDP

| Thành phần | Đặc tả trên `CartPole-v1` |
| :--- | :--- |
| **State S** | Vector 4 biến liên tục s = [x, ẋ, θ, θ̇] ∈ ℝ<sup>4</sup> |
| **Action A** | Rời rạc A = {0 (Trái), 1 (Phải)} |
| **Reward R(s, a)** | `+1.0` cho mỗi bước chưa thất bại (`0.0` tại trạng thái kết thúc `TERM`) |
| **Discount factor γ** | `0.99` |
| **Terminal condition** | Thất bại (`terminated = True`) khi `|x| > 2.4` hoặc `|θ| > 12°`; hết ván (`truncated`) tại bước `500` |

**Trả lời câu hỏi 4.1:**
- **Vì sao CartPole không phải MDP hữu hạn?**
  Vì không gian trạng thái s = [x, ẋ, θ, θ̇] ∈ ℝ<sup>4</sup> là **liên tục** (chứa vô hạn trạng thái thực, thậm chí ẋ, θ̇ không bị chặn trên/dưới), không thể liệt kê thành tập hữu hạn |S| < ∞.
- **Vì sao không thể áp dụng trực tiếp Dynamic Programming?**
  Các thuật toán DP bảng (Value Iteration, Policy Iteration) đòi hỏi hai điều kiện mà `CartPole-v1` nguyên bản không có: (1) **tập trạng thái hữu hạn** để duyệt và lưu bảng V[s], và (2) **ma trận xác suất chuyển trạng thái P(s' | s, a) tường minh** (vốn ẩn bên trong bộ mô phỏng vật lý).

---

### 4.2. Rời rạc hóa trạng thái (State Discretization)

**Cách thực hiện:**
- Giới hạn mỗi chiều trong hộp `bounds`: x ∈ [-2.4, 2.4], ẋ ∈ [-3, 3], θ ∈ [-12°, 12°], θ̇ ∈ [-3, 3], chia đều thành NB bins (đánh chỉ số `0 .. NB - 1`).
- Ánh xạ bộ 4 chỉ số bin `(i_x, i_v, i_θ, i_ω)` thành một chỉ số nguyên duy nhất bằng mixed-radix (`np.ravel_multi_index`): `0 .. NB⁴ - 1`, cộng thêm 1 trạng thái hấp thụ `TERM = NB⁴` (với `NB = 10` → `10,000` state thường + `1 TERM`).

**Trả lời câu hỏi 4.2 (kèm số đo thực nghiệm với ngân sách cố định `N = 500,000` mẫu):**

| `NB` | Số state (NB<sup>4</sup>) | Mật độ λ (`mẫu/(s,a)`) | Bộ nhớ (`nnz`) | Coverage | Thời gian VI | Peak RSS (`PI-spsolve`) | Real Eval (`100 ep`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4` | `256` | `976.6` | `4,261` | `100.00%` | — | — | *(ô quá thô, aliasing mạnh)* |
| `6` | `1,296` | `192.9` | `22,510` | `100.00%` | — | — | *(aliasing mạnh)* |
| `8` | `4,096` | `61.0` | `64,849` | `100.00%` | — | — | *(aliasing trung bình)* |
| **`10`** | **`10,000`** | **`25.0`** | **`134,006`** | **`100.00%`** | **`0.905s`** | **`227.3 MB`** | **`329.23 ± 114.11`** (`min=157`, `17%` đạt `500`) |
| **`14`** | **`38,416`** | **`6.5`** | **`297,154`** | `99.86%` (`110` trống) | `4.240s` (`4.7×`) | **`516.5 MB`** (`3.8× Δ`) | `325.32 ± 119.64` (`min=138`, `18%` đạt `500`) |
| `18` | `104,976` | `2.4` | `379,826` | `90.75%` | `~3.20s` *(khảo sát)* | *(bùng nổ LU fill-in)* | *(sập do `81.8%` unseen stop)* |

1. **Nếu tăng số bins (`NB`) thì điều gì xảy ra?**
   - **Số trạng thái bùng nổ theo lũy thừa bậc 4** (S = NB<sup>4</sup>: từ `256` ở `NB=4` lên `10,000` ở `NB=10`, `38,416` ở `NB=14`, và `104,976` ở `NB=18`), kéo theo chi phí bộ nhớ (`nnz`) và thời gian tính toán tăng mạnh.
   - **Ô nhỏ hơn giúp giảm sai số gộp trạng thái (aliasing):** độ lệch mô phỏng Random Policy so với môi trường thật (`22.3`) giảm dần từ `13.5` (`NB=4`) → `17.5` (`NB=10`) → `19.1` (`NB=14`).
   - **Ngược trực giác — nếu số mẫu cố định, tăng bins làm dữ liệu bị pha loãng nhanh:** mật độ mẫu/cặp (s, a) rơi từ `25.0` (`NB=10`) xuống `6.5` (`NB=14`, xuất hiện `110` cặp trống và `21.98%` state bão hòa ảo V ≈ 100) rồi xuống `2.4` (`NB=18`, `9.25%` cặp trống), làm ước lượng P̂ nhiễu nặng và kéo hiệu năng đi xuống.
2. **Trade-off giữa độ chính xác và chi phí tính toán:**
   - **Bins quá nhỏ (`NB = 4..8`):** rất nhanh và phủ `100%`, nhưng mất thông tin trạng thái (discretization bias).
   - **Bins quá lớn (`NB = 14..18` với `500k` mẫu):** tăng từ `NB=10` lên `NB=14` làm thời gian `VI` tăng `4.7×` (`0.905s → 4.240s`), `PI-iter` tăng `6.2×` (`1.015s → 6.310s`), `PI-spsolve` tăng `11.9×` (`10.10s → 120.20s`, RAM tăng từ `227.3 MB` lên `516.5 MB`), trong khi hiệu năng chơi thật không tăng mà giảm nhẹ (`329.23 → 325.32`).
   - **Điểm cân bằng hợp lý ở mức `500k` mẫu là `NB = 10`**: phủ `100%` không có ô trống, giải DP dưới `1s` và đạt hiệu năng thực tế tốt nhất.

---

### 4.3. Xây dựng Model-Based MDP từ Samples

Thu thập `N = 500,000` transitions `(s, a, r, s', terminated)` lấy mẫu đồng đều trên hộp `bounds` (`seed = 42`), số hóa theo từng `NB`, lưu bảng đếm thưa CSR (`counts_a0.npz`, `counts_a1.npz`, `n_sa.npz`) và ước lượng:

> **P̂(s' | s, a) = count(s, a, s') / count(s, a)** &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp; **R̂(s, a) = (1 / count(s, a)) · Σ r = 1.000** *(trên mọi cặp đã thăm)*

| `NB` | `S = NB⁴` | λ = N / (2 · NB<sup>4</sup>) | Coverage | `n_min (SE_worst)` | Model Random `mean ± std` (`10k ep`) | `unseen stop` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4` | `256` | `976.6` | `100.00%` | `879 (0.017)` | `13.5 ± 9.4` | `0.0%` |
| `6` | `1,296` | `192.9` | `100.00%` | `146 (0.041)` | `15.4 ± 9.8` | `0.0%` |
| `8` | `4,096` | `61.0` | `100.00%` | `33 (0.087)` | `16.8 ± 10.2` | `0.0%` |
| **`10`** | **`10,000`** | **`25.0`** | **`100.00%`** | **`9 (0.167)`** | **`17.5 ± 10.3`** | **`0.0%`** |
| **`14`** | **`38,416`** | **`6.5`** | `99.86%` | `0 (N/A)` | **`19.1 ± 10.9`** | `1.2%` |
| `18` | `104,976` | `2.4` | `90.75%` | `0 (N/A)` | `9.0 ± 6.8` | `81.8%` |

*(Mốc so sánh trên môi trường `CartPole-v1` thật chạy `10,000` episodes Random Policy, `seed = 42`: **`22.3 ± 11.9`**.)*

![Q1: Coverage theo mật độ mẫu lambda và đường lý thuyết 1 - exp(-lambda)](../outputs/phase2/q1_coverage_vs_lambda.png)

![Q2: Phân phối độ dài episode Random Policy — Model vs Môi trường thật](../outputs/phase2/q2_model_vs_real_dist.png)

**Trả lời câu hỏi 4.3:**
1. **Cần bao nhiêu samples để ước lượng tốt?**
   - Độ phủ tuân theo quy luật lý thuyết **Coverage ≈ 1 - e<sup>-λ</sup>** với **λ = N / (2 × NB<sup>4</sup>)** (cả 30 điểm `NB × N` bám khít lý thuyết sai lệch `< 0.02%`).
   - Cần **λ ≥ 5** (N ≥ 10 × NB<sup>4</sup>) để Coverage ≥ 99.3%, và cần **λ ≥ 25** (N ≥ 50 × NB<sup>4</sup>) để phủ **`100%`** không còn ô trống (`n_min > 0`).
   - Với `500,000` mẫu, **chỉ `NB ≤ 10` đạt ngưỡng an toàn λ ≥ 25** (`NB = 10` có `n_min = 9`, `SE_worst = 0.167`). Nếu muốn `SE_worst < 0.10` trên mọi cặp cần λ ≥ 60 (`~1.2 triệu` mẫu cho `NB = 10`); còn muốn `NB = 18` đạt λ = 25 cần **`~5.25 triệu` mẫu**.
2. **Model ước lượng có chính xác không?**
   - **Chỉ là xấp xỉ, không chính xác tuyệt đối.**
   - **R̂(s, a) chính xác tuyệt đối** (`1.000` trên mọi cặp đã thăm) vì `CartPole-v1` luôn cộng `+1` mỗi bước.
   - **P̂(s' | s, a) có 2 nguồn sai số đối nghịch:**
     1. *Sai số rời rạc hóa (aliasing ở `NB` nhỏ):* dù Coverage `100%`, mô phỏng trong model vẫn chết sớm hơn thật (`22.3`), cải thiện dần khi lưới mịn hơn (`13.5` ở `NB=4` → `17.5` ở `NB=10` → `19.1` ở `NB=14`).
     2. *Sai số lấy mẫu (thiếu dữ liệu ở `NB` lớn):* tại `NB = 18`, thiếu `9.25%` cặp làm **`81.8%` ván mô phỏng dừng sớm do `unseen`**, kéo phân phối sập xuống `9.0 ± 6.8`.

---

### 4.4. Áp dụng Dynamic Programming (Value Iteration vs Policy Iteration)

Áp dụng lên mô hình Phase 2 (`NB ∈ {10, 14}`, γ = 0.99, ε = 10<sup>-6</sup>; `TERM` hấp thụ self-loop P = 1, R = 0; cặp chưa thăm ở `NB = 14` gồm `110 / 76,832 = 0.143%` chuyển bảo thủ về `TERM`). Trước khi chạy thật, bộ giải đã vượt qua **kiểm chứng Toy MDP 2 state** (γ = 0.9) khớp nghiệm giải tích **V<sup>*</sup> = (4.1727, 2.8777)** và **π<sup>*</sup> = (a<sub>0</sub>, a<sub>1</sub>)** trên cả 3 biến thể.

> **Value Iteration:** V(s) = max<sub>a</sub> [ R̂(s, a) + γ · Σ<sub>s'</sub> P̂(s' | s, a) · V(s') ] &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp; **Policy Iteration:** Evaluation (lặp `PI-iter` hoặc giải trực tiếp (I - γ · P<sub>π</sub>) · V = R<sub>π</sub>) ↔ Improvement

- **Kiểm tra chéo độ nhất quán:** Với **ε<sub>eval</sub> = 10<sup>-7</sup>** cho `PI-iter` (khử hệ số khuếch đại co **γ / (1 - γ) = 99**), sai số **max|V<sub>iter</sub> - V<sub>direct</sub>| = 6.64 × 10<sup>-6</sup>** (`NB = 10`) và **1.96 × 10<sup>-6</sup>** (`NB = 14`), đạt chặt `< 1e-5`. Chính sách **π<sub>VI</sub>** và **π<sub>PI</sub>** khớp **`100.00%`** ở `NB = 10` và **`99.969%`** ở `NB = 14` (`12` state khác đều hòa Q tuyệt đối ≤ 2.22 × 10<sup>-16</sup>).

**Bảng so sánh đo trên 3 subprocess Python độc lập (`time.perf_counter` & `psutil` Peak RSS tính cả bộ nhớ C/SuperLU):**

| `NB` | Phương pháp | Vòng ngoài | Tổng sweep | Wall-clock (`mean ± std`) | Peak RSS (`+Δ` bộ giải) | Chi phí / vòng ngoài | Chi phí / sweep |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`10`** | **`VI`** | `969` | `969` | **`0.905 ± 0.051s`** | **`126.1 MB`** (`+0.2 MB`) | `0.934 ms` | `0.934 ms` |
| **`10`** | **`PI-iter`** | **`8`** | `4,676` | `1.015 ± 0.036s` | `129.4 MB` (`+3.7 MB`) | `126.9 ms` | **`0.217 ms`** |
| **`10`** | **`PI-spsolve`** | **`8`** | `8` solves | `10.099 ± 0.365s` | **`227.3 MB`** (`+101.6 MB`) | **`1,262.4 ms`** | `1,262.4 ms` |
| **`14`** | **`VI`** | `1,376` | `1,376` | **`4.240 ± 0.442s`** | **`132.9 MB`** (`+6.2 MB`) | `3.082 ms` | `3.082 ms` |
| **`14`** | **`PI-iter`** | **`11`** | `9,774` | `6.310 ± 0.066s` | `140.4 MB` (`+13.1 MB`) | `573.6 ms` | **`0.646 ms`** |
| **`14`** | **`PI-spsolve`** | **`11`** | `11` solves | **`120.201 ± 11.126s`** | **`516.5 MB`** (`+389.0 MB`) | **`10,927.3 ms`** | `10,927.3 ms` |

![Q1: Tốc độ hội tụ max|ΔV| theo tổng sweep tích lũy (NB = 10)](../outputs/phase3/nb_10/convergence.png)

![Q2: So sánh thời gian và Peak RSS trên NB = 10](../outputs/phase3/nb_10/resources.png)

![Q2: Sự bùng nổ thời gian và Peak RSS của PI-spsolve trên NB = 14](../outputs/phase3/nb_14/resources.png)

**Trả lời 2 câu hỏi so sánh Mục 4.4:**
1. **Phương pháp nào hội tụ nhanh hơn?**
   - **Về số vòng ngoài (outer iterations):** **`Policy Iteration`** vượt trội hơn **`120×`** — chỉ cần **`8` vòng** (`NB = 10`) và **`11` vòng** (`NB = 14`), so với **`969`** và **`1,376` vòng** của `Value Iteration`.
   - **Về tổng số sweep và thời gian wall-clock thực tế:** **`Value Iteration` nhanh nhất** (`969` sweeps / **`0.905s`** ở `NB = 10`; `1,376` sweeps / **`4.240s`** ở `NB = 14`). **`PI-iter`** bám rất sát (`1.015s` và `6.310s`) vì dù tổng sweep nhiều hơn `4.8×`–`7.1×`, mỗi sweep Policy Evaluation chỉ nhân **1 ma trận P<sub>π</sub>** (nửa số phần tử khác 0, không tính `max`) nên rẻ hơn `4.3×` so với 1 sweep VI. **`PI-spsolve` chậm nhất**: chậm hơn `VI` **`11.2×`** ở `NB = 10` (`10.10s`) và **`28.3×`** ở `NB = 14` (`120.20s`).
2. **Phương pháp nào tốn tài nguyên hơn?**
   - **`PI-spsolve` tốn tài nguyên vượt trội nhất** cả về RAM lẫn chi phí mỗi vòng: trên `NB = 10` chiếm **`227.3 MB`** (`+101.6 MB` riêng cho bộ giải, `1.262s/vòng`); lên `NB = 14` bùng nổ thành **`516.5 MB`** (`+389.0 MB`, `10.927s/vòng`). Nguyên nhân là hiện tượng **LU fill-in** khi phân rã ma trận **I - γ · P<sub>π</sub>** của đồ thị 4 chiều.
   - **`VI` nhẹ tài nguyên nhất** (`126.1 MB` / `+0.2 MB` ở `NB = 10`, `132.9 MB` / `+6.2 MB` ở `NB = 14`), tiếp theo là **`PI-iter`** (`129.4 MB` / `140.4 MB`).

---

### 4.5. Đánh giá và so sánh (π<sub>DP</sub> vs `Random Agent` trên `CartPole-v1` thật)

Đánh giá chính sách **π<sub>VI</sub>** trên `gym.make("CartPole-v1")` thật (`100` episodes, `seed = 42..141`, clip quan sát vào `bounds` Phase 2 trước khi digitize) so với baseline `Random Agent` (`10,000` episodes, `seed = 42`):

| Tiêu chí so sánh | Random Agent (`10,000 ep`) | DP Policy π<sub>VI</sub> — `NB = 10` (`100 ep`) | DP Policy π<sub>VI</sub> — `NB = 14` (`100 ep`) |
| :--- | :---: | :---: | :---: |
| **1. Reward trung bình (`mean ± std`)** | `22.26 ± 11.92` | **`329.23 ± 114.11`** (**gấp `14.8×`**) | `325.32 ± 119.64` (**gấp `14.6×`**) |
| `min` / `median` / `max` (`%` đạt `500`) | `8` / `19.0` / `113` (`0.0%`) | **`157`** / `295.5` / **`500`** (`17.0%`) | `138` / `294.5` / **`500`** (`18.0%`) |
| **2. Tốc độ hội tụ** | Không học (không hội tụ) | **VI: `969` sweeps (`0.905s`)** / PI: `8` vòng | VI: `1,376` sweeps (`4.240s`) / PI: `11` vòng |
| **3. Độ ổn định (`CV = std / mean`)** | `CV = 53.6%` (đổ gậy ngẫu nhiên sau ~22 bước) | **`CV = 34.7%`** · **`0/100` ván đổ gậy**; `83/83` ván dừng sớm do xe trôi `|x| ≥ 2.4` | `CV = 36.8%` · **`0/100` ván đổ gậy**; `82/82` ván dừng sớm do xe trôi `|x| ≥ 2.4` |

![So sánh phân phối độ dài episode trên CartPole-v1 thật — DP Policy (NB = 10) vs Random Agent](../outputs/phase3/nb_10/eval_vs_random.png)

![Lát cắt V*(s) và ranh giới quyết định π*(s) trên mặt phẳng θ × θ̇ (NB = 10)](../outputs/phase3/nb_10/heatmap_V_pi.png)

**Nhận xét tổng hợp theo 3 tiêu chí:**
1. **Reward trung bình:** Chính sách từ DP (`329.23` ở `NB = 10`) cao gấp **`14.8×`** Random Agent (`22.26`); ngay cả ván tệ nhất của DP (`min = 157`) vẫn cao hơn ván tốt nhất trong `10,000` ván của Random (`max = 113`).
2. **Tốc độ hội tụ:** Random Agent không có cơ chế học nên không bao giờ hội tụ. Ngược lại, DP hội tụ tất định rất nhanh trên mô hình ước lượng (`0.905s` với `VI` ở `NB = 10`) và tự hình thành đúng ranh giới cân bằng vật lý **θ + c · θ̇ = 0** như thấy trên `heatmap_V_pi.png`.
3. **Độ ổn định:** DP ổn định hơn rõ rệt (`CV = 34.7%` vs `53.6%`), **giữ gậy đứng vững 100% số ván (`0/100` ván đổ gậy)**. Toàn bộ các ván chưa đạt trần `500` (`83/83` ở `NB=10`, `82/82` ở `NB=14`) đều do xe trôi chậm vượt biên `|x| ≥ 2.4`, bắt nguồn từ việc Phase 2 lấy mẫu đồng đều toàn hộp 4D (không tập trung on-policy vào quỹ đạo cân bằng nên trung bình chỉ có `25.6` mẫu/cặp ở `NB=10` và `6.2` mẫu/cặp ở `NB=14`, cộng độ rộng bin `x = 0.48 m`).

---

## 5. Phân tích bản chất thuật toán

1. **Dynamic Programming (DP) có cần environment model không?**
   **Có — bắt buộc.** Mọi phép cập nhật Bellman (R<sub>π</sub> + γ · P<sub>π</sub> · V hoặc max<sub>a</sub> [R<sub>a</sub> + γ · P<sub>a</sub> · V]) đều phải tính kỳ vọng tường minh qua toàn bộ ma trận P(s' | s, a) và R(s, a). Trong Phase 3, `VI` và `PI` chỉ đọc trực tiếp `P_0, P_1` (`134k`–`297k` `nnz`) và không gọi môi trường thật lần nào trong lúc lập kế hoạch.
2. **Vì sao phải ước lượng transition probabilities trước khi áp dụng DP?**
   Vì môi trường RL thực tế (`CartPole-v1` là bộ mô phỏng vật lý liên tục) hoạt động như hộp đen, không cung cấp sẵn bảng xác suất chuyển trạng thái hữu hạn. Do đó Phase 2 phải thu `500k` mẫu và đếm tần suất để dựng (P̂, R̂) làm đầu vào cho DP — và chất lượng chính sách π<sub>DP</sub> bị giới hạn trực tiếp bởi độ chính xác của P̂ (khi mật độ giảm từ `25.6` xuống `6.2` mẫu/cặp ở `NB = 14`, có tới `21.98%` state bị bão hòa ảo V ≈ 100).
3. **Nếu state space rất lớn (ví dụ 100.000 trạng thái) thì DP còn khả thi không?**
   - *Về tính toán:* **`PI-spsolve` gần như bất khả thi** do bùng nổ LU fill-in (mới `38.4k` state ở `NB = 14` đã mất `120.2s` và `516.5 MB` Peak RSS), còn `VI` thưa vẫn chạy được trong vài giây (`~3.2s`–`4.8s` tại `NB = 18`, `S = 104,976`).
   - *Về dữ liệu (rào cản chí mạng):* Ở `NB = 18` (`104,976` state) với `500k` mẫu, mật độ rơi xuống λ = 2.4 mẫu/`(s,a)`, Coverage chỉ còn `90.75%` và `81.8%` ván mô phỏng gãy do ô trống; muốn phủ an toàn (λ = 25) cần tới **`~5.25 triệu` mẫu**. Vì vậy DP bảng **không còn khả thi thực tế** khi không gian trạng thái lớn.
4. **Vì sao DP khó áp dụng trực tiếp cho môi trường continuous?**
   DP bảng phải lưu và quét từng trạng thái riêng lẻ, trong khi không gian liên tục ℝ<sup>d</sup> có vô hạn trạng thái. Nếu ép rời rạc hóa thành NB bins mỗi chiều thì số trạng thái bùng nổ theo hàm mũ NB<sup>d</sup> (**Curse of Dimensionality** — mới d = 4 ở CartPole mà 10<sup>4</sup> → 14<sup>4</sup> → 18<sup>4</sup> đã vượt `100k` state), đồng thời luôn vướng trade-off giữa **aliasing** (ô thô gây trôi biên `|x| ≥ 2.4`) và **thiếu mẫu** (ô mịn gây ô trống & vòng lặp ảo).
5. **Ưu điểm và nhược điểm lớn nhất của model-based DP là gì?**
   - **Ưu điểm lớn nhất:** Khi có mô hình (P̂, R̂) đáng tin cậy, DP hội tụ **nhanh, tất định và có bảo chứng tối ưu toàn cục** trên mô hình đó (chỉ mất `0.905s` cho `NB = 10`, nâng return lên `329.23` — gấp `14.8×` Random mà không cần thêm tương tác môi trường lúc giải).
   - **Nhược điểm lớn nhất:** Phụ thuộc tuyệt đối vào độ chính xác của mô hình ước lượng (**model bias / aliasing**) và **không mở rộng được lên không gian liên tục hoặc nhiều chiều** do bùng nổ O(NB<sup>d</sup>) ở cả dữ liệu lấy mẫu lẫn chi phí bộ nhớ/tính toán.
