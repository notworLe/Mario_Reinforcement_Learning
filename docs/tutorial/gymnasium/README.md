---
title: Hướng dẫn sử dụng Gymnasium & Tra cứu API
doc_type: Tutorial
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-11
updated: 2026-12-14
version: 0.2.2
status: draft
---

# Hướng dẫn sử dụng Gymnasium

Tài liệu hướng dẫn thực hành cách dùng **Gymnasium**, sample code chuẩn, danh sách API cốt lõi và mẹo sử dụng cho dự án Mario RL.

> **Kiến thức nền tảng** (`State` vs `Observation`, `Discrete` vs `Box`, `terminated` vs `truncated`, lý do cần Wrapper cho Mario) đã được tách riêng tại [`docs/learning/01_gymnasium_concepts.md`](../../learning/01_gymnasium_concepts.md).

---

## 1. Cài đặt nhanh

```bash
pip install gymnasium
# Nếu muốn render đồ họa cơ bản (CartPole, Classic Control...)
pip install "gymnasium[classic-control]"
```

---

## 2. Sample Code

### 2.1. Vòng lặp tương tác chuẩn (`CartPole-v1`)

```python
import gymnasium as gym

# 1. Khởi tạo môi trường
env = gym.make("CartPole-v1", render_mode="human")

# 2. Reset để bắt đầu episode đầu tiên (bắt buộc trước khi step)
obs, info = env.reset(seed=42)

for _ in range(500):
    action = env.action_space.sample()  # Tạm chọn ngẫu nhiên (sau này thay bằng Agent)
    obs, reward, terminated, truncated, info = env.step(action)

    # 3. Khi kết thúc ván chơi -> bắt buộc reset trước bước tiếp theo
    if terminated or truncated:
        obs, info = env.reset()

# 4. Giải phóng tài nguyên & đóng cửa sổ
env.close()
```

**Giải thích từng dòng:**
- `gym.make(id, render_mode=...)`: Tạo môi trường theo ID. `render_mode="human"` bật cửa sổ xem trực tiếp.
- `env.reset(seed=42)`: Khởi tạo ván mới, cố định seed để tái lập kết quả, trả về `(obs, info)`.
- `env.action_space.sample()`: Lấy ngẫu nhiên 1 hành động hợp lệ để kiểm tra pipeline.
- `env.step(action)`: Gửi nút bấm vào game, trả về 5 giá trị `(obs, reward, terminated, truncated, info)`.
- `if terminated or truncated`: Phát hiện kết thúc episode (do luật game hoặc hết giới hạn bước) để `reset()`.
- `env.close()`: Đóng cửa sổ và dọn bộ nhớ.

### 2.2. Inspect thông số môi trường & theo dõi 1 Episode

```python
import gymnasium as gym

env = gym.make("CartPole-v1")

# In không gian đầu vào, đầu ra và giới hạn bước
print("Observation space:", env.observation_space)
print("Action space:", env.action_space)
print("Max steps / episode:", env.spec.max_episode_steps)

obs, info = env.reset()
total_reward = 0.0
step_count = 0

while True:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    step_count += 1

    if terminated or truncated:
        reason = "terminated (luật game)" if terminated else "truncated (hết bước/giờ)"
        print(f"Kết thúc sau {step_count} bước | Lý do: {reason} | Tổng reward: {total_reward}")
        print("Info cuối ván:", info)
        break

env.close()
```

### 2.3. Bọc Wrappers xử lý ảnh (áp dụng cho game ảnh như Mario)

```python
import gymnasium as gym
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation, FrameStackObservation

# Giả sử env là môi trường trả về ảnh RGB (H, W, 3)
env = GrayscaleObservation(env, keep_dim=False)      # (H, W, 3) -> (H, W)
env = ResizeObservation(env, shape=(84, 84))         # (H, W) -> (84, 84)
env = FrameStackObservation(env, stack_size=4)       # (84, 84) -> (4, 84, 84)
```

### 2.4. Config giới hạn bước & Tự định nghĩa Reward mới (Reward Shaping)

```python
import gymnasium as gym

class CustomRewardWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        x, v, angle, omega = obs

        # Tự định nghĩa lại reward dựa trên obs / terminated / info
        if terminated:
            reward = -10.0                 # Phạt nặng nếu đổ gậy hoặc trượt biên
        else:
            reward = 1.0 - abs(x) * 0.2    # Khuyến khích giữ xe gần trung tâm x=0

        return obs, reward, terminated, truncated, info

# Đổi giới hạn bước trực tiếp bằng max_episode_steps rồi bọc Wrapper
env = gym.make("CartPole-v1", max_episode_steps=200)
env = CustomRewardWrapper(env)
```
*(Nếu chỉ biến đổi số `reward` cũ mà không cần `obs`/`info`, có thể kế thừa gọn hơn từ `gym.RewardWrapper` và override `reward(self, reward)`.)*

---

## 3. Danh sách API cốt lõi cần làm việc

### 3.1. Nhóm khởi tạo & đăng ký môi trường
| API | Công dụng |
| :--- | :--- |
| `gym.make(id, **kwargs)` | Tạo 1 instance môi trường theo tên ID (vd: `"CartPole-v1"`). |
| `gym.make_vec(id, num_envs=4)` | Tạo nhiều môi trường chạy song song để tăng tốc thu thập dữ liệu train. |
| `gym.pprint_registry()` | In danh sách toàn bộ môi trường đang có sẵn. |
| `gym.register(id, entry_point)` | Đăng ký custom environment mới. |

### 3.2. Nhóm phương thức của `Env`
| API | Công dụng |
| :--- | :--- |
| `env.reset(seed=None, options=None)` | Bắt đầu episode mới, trả về `(obs, info)`. |
| `env.step(action)` | Thực thi 1 hành động, trả về `(obs, reward, terminated, truncated, info)`. |
| `env.render()` | Xuất khung hình hiện tại (khi dùng `render_mode="rgb_array"`). |
| `env.close()` | Đóng môi trường và giải phóng tài nguyên. |

### 3.3. Nhóm thuộc tính kiểm tra (Inspection)
| Thuộc tính | Công dụng |
| :--- | :--- |
| `env.observation_space` | Mô tả kiểu dữ liệu, shape, min/max của `obs` (vd: `Box`, `Discrete`). |
| `env.action_space` | Mô tả tập hành động hợp lệ (vd: `Discrete(7)`). |
| `env.spec` | Thông tin cấu hình môi trường (vd: `env.spec.max_episode_steps`). |
| `env.unwrapped` | Truy cập trực tiếp lớp môi trường gốc bỏ qua toàn bộ Wrapper bên ngoài. |

### 3.4. Nhóm `Spaces` & `Wrappers` hay dùng
| API | Công dụng |
| :--- | :--- |
| `space.sample()` | Lấy 1 mẫu ngẫu nhiên hợp lệ trong `action_space` / `observation_space`. |
| `space.contains(x)` | Kiểm tra giá trị `x` có hợp lệ trong space hay không. |
| `gym.Wrapper` / `ObservationWrapper` / `ActionWrapper` / `RewardWrapper` | Lớp cha để tự viết custom wrapper (vd: Skip Frame, chỉnh Reward cho Mario). |
| `GrayscaleObservation`, `ResizeObservation`, `FrameStackObservation` | Bộ wrapper tiền xử lý ảnh có sẵn trong `gymnasium.wrappers`. |
| `RecordVideo` | Quay lại video quá trình Agent chơi game để đánh giá trực quan. |

---

## 4. Liên kết tài liệu API chính thức

- **Trang chủ Gymnasium:** https://gymnasium.farama.org/
- **Basic Usage (Hướng dẫn nhanh):** https://gymnasium.farama.org/introduction/basic_usage/
- **Core Env API (`reset`, `step`, `render`, `close`):** https://gymnasium.farama.org/api/env/
- **Spaces API (`Box`, `Discrete`, `MultiDiscrete`, `Dict`):** https://gymnasium.farama.org/api/spaces/
- **Wrappers API (danh sách wrapper dựng sẵn & tự viết):** https://gymnasium.farama.org/api/wrappers/
- **Vectorized Environments (`make_vec`):** https://gymnasium.farama.org/api/vector/
- **Shimmy (cầu nối chuyển `gym` cũ → `gymnasium`):** https://shimmy.farama.org/

---

## 5. Hướng dẫn & Tips thực chiến (dành cho Mario RL)

1. **Tắt `render_mode="human"` khi train thật:** Render cửa sổ làm chậm tốc độ huấn luyện hàng chục lần. Chỉ bật khi kiểm tra hoặc xem model đã train chơi thử.
2. **Luôn kiểm tra đủ `terminated or truncated`:** Không chỉ kiểm tra `terminated`, vì nhiều môi trường kết thúc bằng `truncated` (hết thời gian/quá bước).
3. **Bắt buộc `reset()` ngay sau khi ván kết thúc:** Gọi `step()` tiếp trên môi trường đã `terminated`/`truncated` sẽ gây cảnh báo hoặc dữ liệu sai lệch.
4. **Cố định `seed` khi debug & so sánh thí nghiệm:** Dùng `env.reset(seed=...)` và `env.action_space.seed(...)` để đảm bảo kết quả tái lập được.
5. **Kiểm tra shape sau mỗi lần thêm Wrapper:** In lại `env.observation_space` sau khi xếp chồng nhiều Wrapper (Grayscale → Resize → FrameStack) để chắc chắn đúng tensor shape trước khi đưa vào CNN.
6. **Lưu ý tương thích `gym-super-mario-bros`:** Thư viện Mario có sẵn viết theo API `gym` cũ (`step()` chỉ trả 4 giá trị). Khi dùng với Gymnasium / Stable-Baselines3, cần bọc qua `shimmy` (`GymV21CompatibilityV0`) hoặc viết một Compatibility Wrapper chuyển 4 giá trị → 5 giá trị.
7. **Dùng `info` để debug & thiết kế Reward:** Với Mario, in `info` ở mỗi bước để theo dõi `x_pos`, `life`, `time`, `flag_get` — đây là căn cứ để kiểm tra Agent chết hay qua màn.
8. **Hiển thị `state` / `reward` trực tiếp lên màn hình game (HUD):**
   - *Nhanh (1 dòng, giữ `render_mode="human"`):* gọi `pygame.display.set_caption(f"step={step} | x={obs[0]:.2f} | angle={obs[2]:.2f}")` để hiện trên thanh tiêu đề cửa sổ.
   - *Chuẩn (vẽ chữ đè trực tiếp trong khung hình, áp dụng được cho cả Mario):* dùng `render_mode="rgb_array"` → lấy ảnh bằng `frame = env.render()` → vẽ frame và chữ HUD lên cửa sổ bằng `pygame` (hoặc `cv2.putText`).
