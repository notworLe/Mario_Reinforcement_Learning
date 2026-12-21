---
title: Khái niệm cốt lõi Gymnasium & Reinforcement Learning
doc_type: Learning
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-13
updated: 2026-12-14
version: 0.1.6
status: draft
---

# 01. Khái niệm cốt lõi Gymnasium & RL

Tổng hợp ngắn gọn các khái niệm nền tảng cần hiểu khi làm quen với Gymnasium cho bài toán Mario tự học chơi.

> Xem cách viết code & tra cứu API tại [`learning/tutorial/gymnasium/README.md`](../tutorial/gymnasium/README.md).

---

## 1. Tư duy vòng lặp Agent – Environment

Reinforcement Learning hoạt động theo vòng lặp tương tác liên tục giữa **Agent (AI)** và **Environment (Game)**:

```mermaid
flowchart LR
    A["Environment (Game)"] -- "obs, reward, terminated, truncated, info" --> B["Agent (AI)"]
    B -- "action (nút bấm)" --> A
```

- **Agent** quan sát trạng thái (`obs`) → chọn 1 hành động (`action`).
- **Environment** thực hiện hành động đó → chuyển sang trạng thái mới và trả về điểm thưởng/phạt (`reward`).

---

## 2. 4 thành phần cơ bản trong 1 bước tương tác

| Thành phần | Ý nghĩa | Ví dụ với `CartPole-v1` | Ví dụ với Mario |
| :--- | :--- | :--- | :--- |
| `observation_space` | Dữ liệu AI nhìn thấy | `Box(4,)` — 4 thông số vật lý | `Box(0, 255, (240, 256, 3))` — ảnh màn hình RGB |
| `action_space` | Tập nút bấm AI chọn được | `Discrete(2)` — Trái (`0`), Phải (`1`) | `Discrete(7)` — 7 tổ hợp nút (chạy, nhảy...) |
| `reward` | Điểm thưởng / phạt mỗi bước | `+1.0` mỗi bước giữ được gậy | Đi sang phải `+`, đứng yên/chết `-` |
| Kết thúc episode | Điều kiện dừng 1 ván chơi | `terminated` (ngã gậy/lệch khung) hoặc `truncated` (đủ 500 bước) | `terminated` (chết/chạm cờ) hoặc `truncated` (hết giờ) |

### Phân biệt `terminated` vs `truncated`
Một episode kết thúc khi `terminated or truncated`:
- **`terminated = True`**: Kết thúc **tự nhiên theo luật game** (thua/chết hoặc thắng/qua màn).
- **`truncated = True`**: Kết thúc **do bị cắt ngang** (chạm giới hạn số bước `max_episode_steps` hoặc hết giờ).

> **Hiểu nhầm hay gặp:** Bộ **5 biến** `(obs, reward, terminated, truncated, info)` **KHÔNG** phải quy định riêng của `CartPole`, mà là **chuẩn chung bắt buộc của mọi môi trường Gymnasium** (để 1 thuật toán RL cắm được vào mọi game mà không sửa vòng lặp).
> - Khác nhau giữa các game là **giá trị bên trong** mỗi biến (vd: `obs` của CartPole là 4 số, của Mario là ảnh `(240, 256, 3)`; `info` của CartPole rỗng `{}`, của Mario chứa `x_pos`, `life`, `time`, `flag_get`...).
> - Riêng `gym-super-mario-bros` gốc trả về **4 biến** `(obs, reward, done, info)` là vì nó dùng thư viện **`gym` cũ** (gộp `terminated` + `truncated` thành `done`), không phải do đặc thù game Mario. Khi bọc wrapper sang Gymnasium, nó vẫn trả đúng 5 biến.

---

## 3. Phân biệt 2 kiểu Space hay gặp nhất: `Discrete` vs `Box`

| Kiểu Space | Bản chất | Ví dụ thực tế |
| :--- | :--- | :--- |
| `Discrete(n)` | Tập **rời rạc** gồm `n` số nguyên từ `0` đến `n - 1` | `Discrete(2)` = `{0, 1}` (2 hành động); `Discrete(16)` = 16 ô trong game lưới |
| `Box(low, high, shape, dtype)` | Mảng số **liên tục / nhiều chiều** (vector 1D hoặc ảnh 2D/3D) | Vector 4 số của CartPole; ảnh RGB `(240, 256, 3)` hoặc ảnh xám 2D `(84, 84)` của Mario |

> **Lưu ý quan trọng:** Không phải môi trường nào `observation_space` cũng là ảnh 2D — tùy game mà nó là `Discrete` (chỉ số trạng thái), `Box` 1D (vector tọa độ/vận tốc), hay `Box` 2D/3D (khung hình ảnh).

### Cách đọc `Box(low, high, shape, dtype)` — Ví dụ `CartPole-v1`

```text
Box([-4.8, -inf, -0.41887903, -inf], [4.8, inf, 0.41887903, inf], (4,), float32)
```

- **Mảng 1 (`low`)**: Giá trị nhỏ nhất của từng phần tử.
- **Mảng 2 (`high`)**: Giá trị lớn nhất của từng phần tử (`±inf` = không giới hạn).
- **`(4,)` (`shape`)**: **Mảng 1D (`ndim = 1`)** gồm 4 phần tử → xét trong không gian vector Toán/RL là **vector 4 chiều ($\mathbb{R}^4$)** *(giống 1 điểm không gian 3D `[x, y, z]` lưu bằng mảng 1D `shape=(3,)` nhưng gọi là vector 3 chiều)*.
- **`float32` (`dtype`)**: Kiểu số thực 32-bit.

| Chỉ số | Ý nghĩa trong `CartPole-v1` | Khoảng `low` → `high` | Ngưỡng thua thực tế (`terminated`) |
| :--- | :--- | :--- | :--- |
| `[0]` | Vị trí xe (Cart Position) | `-4.8` → `+4.8` | Vượt `±2.4` |
| `[1]` | Vận tốc xe (Cart Velocity) | `-inf` → `+inf` | Không giới hạn |
| `[2]` | Góc nghiêng gậy (Pole Angle) | `-0.419` → `+0.419` rad (`≈ ±24°`) | Nghiêng quá `±12°` (`±0.2095` rad) |
| `[3]` | Vận tốc góc gậy | `-inf` → `+inf` | Không giới hạn |

*Liên hệ sang Mario:* `Box(0, 255, (240, 256, 3), uint8)` → pixel từ `0` đến `255`, ảnh RGB `(Cao, Rộng, 3 kênh)`, kiểu số nguyên 8-bit.

### Q&A: Vì sao mảng 1D `shape=(4,)` lại gọi là "4 chiều"?
- **Chiều mảng NumPy (`obs.ndim` / tensor rank):** `CartPole` (`shape=(4,)`) và `MountainCar` (`shape=(2,)`) đều là **mảng 1D (`ndim = 1`)**.
- **Chiều không gian vector trong Toán & RL ($\mathbb{R}^d$):** Tính theo **số biến độc lập (features)** trong vector (giống 1 điểm 3D `[x, y, z]` lưu bằng mảng 1D `shape=(3,)` nhưng vẫn là vector 3 chiều $\in \mathbb{R}^3$).
  - Vì vậy trong RL: `CartPole` có không gian trạng thái **4 chiều** ($\mathbb{R}^4$) → chia 10 bins mỗi biến sẽ ra $10^4 = 10{,}000$ trạng thái; `MountainCar` là **2 chiều** ($\mathbb{R}^2$).

---

## 4. `State space` vs `Observation space`

- **State (Trạng thái thật):** Toàn bộ thông tin nội bộ của game engine (RAM, tọa độ mọi vật thể kể cả ngoài khung hình, vận tốc, timer...).
- **Observation (Quan sát):** Phần thông tin mà **Agent thực sự nhìn thấy**.

| Loại môi trường | Quan hệ `Observation` & `State` | Ví dụ |
| :--- | :--- | :--- |
| **Quan sát hoàn toàn** *(Fully Observable)* | `Observation == State` (`observation_space` chính là `state_space`) | `CartPole-v1`, Cờ vua |
| **Quan sát một phần** *(Partially Observable)* | `Observation` chỉ là 1 góc nhìn của `State` | Mario (chỉ thấy 1 ảnh màn hình, không thấy quái ngoài khung hình hay vận tốc từ 1 ảnh tĩnh) |

### Vì sao Gymnasium không có `env.state_space`?
- Theo nguyên tắc RL, Agent chỉ được ra quyết định dựa trên `observation` (không được "ăn gian" đọc trực tiếp state ẩn trong RAM).
- Vì vậy Gymnasium dùng thống nhất **`env.observation_space`** và giá trị **`obs`** (trả về từ `reset()` / `step()`).
- Với `CartPole-v1`, vì quan sát hoàn toàn nên in `obs` chính là in `state` hiện tại.
- Với Mario, nếu cần xem thông số nội bộ để debug hoặc thiết kế reward (`x_pos`, `y_pos`, `life`, `time`, `flag_get`), đọc từ dict **`info`** trả về sau mỗi `step()`.

### State space là liên tục hay rời rạc?
- **Tùy game** — có thể rời rạc hoặc liên tục:
  - **Rời rạc (`Discrete`):** Số trạng thái hữu hạn, đếm được (vd: `FrozenLake` 16 ô) → dùng Q-table được.
  - **Liên tục (`Box(..., float32)`):** Vô số giá trị số thực — **`CartPole-v1` là liên tục** → không thể lập Q-table trực tiếp, cần Deep RL (DQN/PPO) hoặc rời rạc hóa.
  - **Ảnh game (Mario `Box(0, 255, ..., uint8)`):** Pixel là số nguyên rời rạc nhưng số tổ hợp ảnh cực khổng lồ và thường chuẩn hóa về số thực `[0, 1]` → thực tế xử lý như không gian liên tục/siêu chiều bằng **CNN + Deep RL**.

---

## 5. Tại sao game ảnh (Mario) cần Wrapper?

Ảnh gốc `(240, 256, 3)` quá nặng để huấn luyện nhanh và **1 ảnh tĩnh không thể hiện được chuyển động** (không biết Mario đang nhảy lên hay đang rơi xuống). Vì vậy cần tiền xử lý qua chuỗi **Wrapper**:

1. **Grayscale (ảnh xám):** Màu sắc ít quan trọng bằng hình dáng vật cản → giảm 3 lần dung lượng dữ liệu.
2. **Resize (`84x84`):** Giảm kích thước ảnh để mạng CNN học nhanh và tốn ít VRAM hơn.
3. **Frame Stack (gộp 4 frame):** Tạo tensor `(4, 84, 84)` giúp AI suy ra **hướng di chuyển & vận tốc** từ sự thay đổi giữa các khung hình liên tiếp.
4. **Skip Frame (lặp hành động `k` frame):** Trong game 60fps, 1 frame quá ngắn để đổi nút liên tục; giữ cùng 1 nút trong 4 frame giúp giảm nhiễu quyết định và tăng tốc huấn luyện.

---

## 6. Reward & Điều kiện kết thúc Episode (CartPole vs Mario)

### `CartPole-v1`
- **Cách tính Reward:** Mỗi bước trụ được nhận **`+1.0`** (kể cả bước cuối cùng làm kết thúc ván). Tổng reward = số bước giữ được gậy (tối đa `500.0`).
- **Episode kết thúc khi gặp 1 trong 3 điều kiện:**
  1. `terminated = True`: Góc gậy vượt quá `±12°` (`abs(obs[2]) > 0.2095` rad).
  2. `terminated = True`: Xe đi ra ngoài biên `±2.4` (`abs(obs[0]) > 2.4`).
  3. `truncated = True`: Đạt giới hạn `500` bước (`env.spec.max_episode_steps`).

### Mario (`gym-super-mario-bros`)
- **Cách tính Reward mặc định:** `r = v + c + d`
  - `v = x1 - x0`: Tiến sang phải (`+`), đi lùi (`-`).
  - `c = t1 - t0`: Trừ nhẹ khi đồng hồ giảm (tránh việc đứng yên).
  - `d`: Phạt nặng (`-15`) khi chết.
- **Episode kết thúc khi:**
  - `terminated = True`: Hết mạng (chết) hoặc chạm cờ qua màn (`info["flag_get"] == True`).
  - `truncated = True`: Hết thời gian màn chơi hoặc chạm giới hạn bước nếu bọc `TimeLimit`.

### Tùy chỉnh luật & Reward (Reward Shaping)
- Không cần sửa mã nguồn thư viện gốc — trong Gymnasium ta dùng **Wrapper** (`gym.Wrapper` hoặc `gym.RewardWrapper`) để:
  - **Đổi điều kiện kết thúc / giới hạn bước:** truyền `max_episode_steps=...` lúc `gym.make()`, hoặc tự kiểm tra ngưỡng mới trong `step()` của Wrapper.
  - **Thiết kế Reward mới (Reward Shaping):** tính lại `reward` từ `obs`, `terminated`, `info` (rất hay dùng cho Mario: thưởng thêm khi ăn nấm, chạm cờ, nhảy qua hố; phạt khi kẹt đứng yên quá lâu).
