---
title: Lab 1 — Báo cáo Nghiệm thu Phase 1 (Mục 1 – 3)
doc_type: Lab Acceptance Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-14
updated: 2026-12-14
version: 1.1.0
status: draft
---

# LAB 1 — BÁO CÁO NGHIỆM THU PHASE 1 (MỤC 1 – 3)

> **Đề bài:** [`REQUIREMENT.md`](REQUIREMENT.md) · **Phạm vi:** Mục 1 (Cài đặt thư viện), Mục 2 (Phân tích `CartPole-v1` & `MountainCar-v0`), Mục 3 (Random Agent & Learning Curve).

---

## 1. Cài đặt môi trường & thư viện

| Thành phần | Phiên bản xác minh |
| :--- | :--- |
| `Python` | `3.13.14` |
| `gymnasium` | `1.4.0` |
| `numpy` | `2.5.1` |
| `matplotlib` | `3.11.0` |
| `pygame` | `2.6.1` |

---

## 2. Phân tích môi trường `CartPole-v1` & `MountainCar-v0`

### 2.1. Thông số thực tế

Script thực thi: [`labs/lab1/scripts/cart_poly.py`](../scripts/cart_poly.py) (`CartPole-v1`), [`labs/lab1/scripts/mountain_car.py`](../scripts/mountain_car.py) (`MountainCar-v0`).

| Thành phần | `CartPole-v1` | `MountainCar-v0` |
| :--- | :--- | :--- |
| **Observation space** | `Box([-4.8, -inf, -0.4189, -inf], [4.8, inf, 0.4189, inf], (4,), float32)` | `Box([-1.2, -0.07], [0.6, 0.07], (2,), float32)` |
| **Các biến trạng thái** | `[x, v, angle, omega]` | `[position, velocity]` |
| **Action space** | `Discrete(2)`: `{0: Trái, 1: Phải}` | `Discrete(3)`: `{0: Trái, 1: Không nhấn, 2: Phải}` |
| **Reward / bước** | `+1.0` mỗi bước chưa kết thúc (gồm cả bước cuối) | `-1.0` mỗi bước chưa lên tới đích |
| **`max_episode_steps`** | `500` | `200` |
| **`terminated`** | `|x| > 2.4` hoặc `|angle| > 0.2095` rad (`±12°`) | `position >= 0.5` (xe lên tới cờ) |
| **`truncated`** | Đạt `500` bước | Hết `200` bước chưa lên tới cờ |

**Video demo HUD:**
- **CartPole-v1 (terminated / no truncate):** Demo: [`../media/video/cart_poly_no_truncate.mp4`](../media/video/cart_poly_no_truncate.mp4)
- **CartPole-v1 (truncate tại 500 bước):** Demo: [`../media/video/cart_poly_truncate.mp4`](../media/video/cart_poly_truncate.mp4)
- **MountainCar-v0 (truncate & no truncate):** Demo: [`../media/video/mountain_car_truncate.mp4`](../media/video/mountain_car_truncate.mp4) *(riêng MountainCar: `no truncate = truncate` vì dễ nhìn)*

### 2.2. Trả lời câu hỏi Mục 2

1. **Observation có bao nhiêu chiều?**
   - `CartPole-v1`: vector 4 chiều ($\mathbb{R}^4$, `shape=(4,)`): vị trí xe, vận tốc xe, góc gậy, vận tốc góc gậy.
   - `MountainCar-v0`: vector 2 chiều ($\mathbb{R}^2$, `shape=(2,)`): vị trí xe, vận tốc xe.
2. **State space là liên tục hay rời rạc?**
   - **Liên tục (Continuous)** ở cả 2 môi trường (`Box(..., float32)`). Cả 2 là môi trường quan sát hoàn toàn nên `State == Observation`.
3. **Action space là rời rạc hay liên tục?**
   - **Rời rạc (Discrete)**: `CartPole-v1` gồm 2 hành động (`Discrete(2)`), `MountainCar-v0` gồm 3 hành động (`Discrete(3)`).
4. **Reward được tính như thế nào?**
   - `CartPole-v1`: `+1.0` mỗi bước trụ được; tổng reward = số bước sống sót (tối đa `500.0`).
   - `MountainCar-v0`: `-1.0` mỗi bước cho tới khi đạt `position >= 0.5` (thưởng thưa, phạt thời gian; tối thiểu `-200.0`).
5. **Khi nào episode kết thúc?**
   - Khi `terminated or truncated`:
     - `CartPole-v1`: vượt biên `|x| > 2.4`, gậy nghiêng quá `±12°` (`terminated`), hoặc hết `500` bước (`truncated`).
     - `MountainCar-v0`: chạm cờ `position >= 0.5` (`terminated`), hoặc hết `200` bước (`truncated`).

---

## 3. Random Agent & Learning Curve

### 3.1. Kết quả thực nghiệm (`200 episodes`, `seed=42`, `window=20`)

Script thực thi: [`labs/lab1/scripts/random_agent.py`](../scripts/random_agent.py).

| Chỉ số | `CartPole-v1` | `MountainCar-v0` |
| :--- | :---: | :---: |
| **Reward trung bình ± std** | **`23.76 ± 14.05`** | **`-200.00 ± 0.00`** |
| **Min / Max reward** | `9` / `91` *(tối đa: `500`)* | `-200` / `-200` *(thắng: `> -200`)* |
| **Trung bình nửa đầu (100 ep)** | `25.22` | `-200.00` |
| **Trung bình nửa sau (100 ep)** | `22.31` | `-200.00` |
| **Tỷ lệ đạt mục tiêu** | `0 / 200` (`0%`) | `0 / 200` (`0%`) |

![CartPole-v1 Random Agent Learning Curve](../outputs/phase1/random_agent_learning_curve.png)

![MountainCar-v0 Random Agent Learning Curve](../outputs/phase1/random_agent_mountaincar_v0_learning_curve.png)

### 3.2. Phân tích & Trả lời câu hỏi Mục 3

1. **Reward trung bình của Random Agent là bao nhiêu?**
   - `CartPole-v1`: **`23.76 ± 14.05`** (chỉ đạt ~4.8% mức tối đa `500`).
   - `MountainCar-v0`: **`-200.00 ± 0.00`** (thất bại 100% số episode).
2. **Có xu hướng tăng theo thời gian không?**
   - **Không.** Trên `CartPole-v1`, nửa sau (`22.31`) không cao hơn nửa đầu (`25.22`), đường trung bình trượt dao động ngang quanh ~23. Trên `MountainCar-v0`, đường cong phẳng tuyệt đối ở `-200.00`.
3. **Random Agent có hội tụ không?**
   - **Không hội tụ về policy tối ưu** (không học, không cải thiện hiệu năng). Đường reward trung bình tích lũy chỉ **hội tụ thống kê** (theo Luật số lớn) về giá trị kỳ vọng cố định của hành động ngẫu nhiên.
4. **Vì sao cần một Policy học được?**
   - Random Agent bỏ qua `obs` và không cập nhật từ `reward`. Một policy học được $\pi(a \mid s)$ ánh xạ đúng trạng thái sang hành động tối ưu dài hạn (giữ thăng bằng ở `CartPole-v1`; phối hợp chuỗi hành động lấy đà ở `MountainCar-v0`) để vượt xa baseline ngẫu nhiên.

---

## 4. Nghiệm thu Phase 1

| Hạng mục | Trạng thái | Artifact |
| :--- | :---: | :--- |
| Mục 1: Cài đặt thư viện | ✅ Đạt | `gymnasium 1.4.0`, `numpy 2.5.1`, `matplotlib 3.11.0` |
| Mục 2: Inspect & HUD 2 môi trường | ✅ Đạt | [`cart_poly.py`](../scripts/cart_poly.py), [`mountain_car.py`](../scripts/mountain_car.py) |
| Mục 3: Random Agent (`200 ep`) & Learning Curve | ✅ Đạt | [`random_agent.py`](../scripts/random_agent.py), 2 ảnh `.png` |

**Kết luận chuyển sang Phase 2:** State space của `CartPole-v1` là liên tục ($\mathbb{R}^4$), không hữu hạn, nên bước tiếp theo cần **rời rạc hóa trạng thái (bins)** và ước lượng mô hình chuyển trạng thái từ samples trước khi áp dụng Dynamic Programming.
