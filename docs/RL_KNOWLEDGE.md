# Ghi chú Reinforcement Learning

## 1. Thuật ngữ RL

### Khung bài toán
| Thuật ngữ | Ý nghĩa |
|---|---|
| Agent / Environment | Bộ ra quyết định / thế giới phản hồi |
| State $s$, Action $a$, Reward $r$ | Trạng thái, hành động, phần thưởng tức thời |
| Transition $P(s' \mid s,a)$ | Xác suất sang trạng thái kế tiếp |
| Episode | Một lượt chơi từ đầu đến khi kết thúc |
| Terminated / Truncated | Kết thúc thật (thất bại/đạt đích) / bị cắt do hết giới hạn bước |
| MDP $(S,A,P,R,\gamma)$ | Khung toán học của bài toán |
| Discount $\gamma$ | Hệ số giảm giá trị thưởng tương lai |

### Mục tiêu
| Thuật ngữ | Ý nghĩa |
|---|---|
| Return $G_t=\sum_k \gamma^k r_{t+k}$ | Tổng thưởng chiết khấu |
| Policy $\pi(a \mid s)$ | Quy tắc chọn action (thứ cần học) |
| Value $V^\pi(s)$ | Return kỳ vọng từ $s$ khi theo $\pi$ |
| Q-value $Q^\pi(s,a)$ | Như trên nhưng bắt buộc làm $a$ trước |
| Optimal $V^*, Q^*, \pi^*$ | Bản tốt nhất có thể |

### Phương trình
- **Bellman expectation / optimality:** $V$ của state này biểu diễn qua $V$ của state kế.
- **Backup:** cập nhật giá trị của **một** state.
- **Sweep:** một lượt duyệt **toàn bộ** state (mỗi state backup một lần).
- **Contraction:** tính chất khiến lặp Bellman luôn hội tụ (hệ số $\gamma$).

### Phân loại thuật toán
- **Model-based / Model-free:** có / không dùng $(P,R)$.
- **Planning / Learning:** tính trên model / học từ tương tác.
- **Prediction / Control:** tính $V^\pi$ / tìm $\pi^*$.
- **On-policy / Off-policy:** học từ chính policy đang chạy / từ dữ liệu của policy khác.
- **Tabular / Function approximation:** bảng / dùng mạng (DQN).

### Khám phá
- **Exploration vs Exploitation:** thử cái mới / dùng cái đã biết tốt.
- **$\varepsilon$-greedy:** xác suất $\varepsilon$ chọn action ngẫu nhiên.

---

## 2. RL khác Deep Learning pipeline ở đâu

| | Deep Learning | RL |
|---|---|---|
| Dữ liệu | Dataset cố định, có nhãn | Tự sinh từ tương tác, không có nhãn đúng |
| Tín hiệu học | Loss so với label | Reward (thưa, trễ) |
| Phân phối dữ liệu | Cố định (i.i.d.) | Đổi theo policy (non-stationary) |
| Vấn đề cốt lõi | Overfit / generalize | Credit assignment, exploration |
| Đánh giá | Accuracy trên test set | Return trung bình trên nhiều episode |
| Hội tụ | Loss giảm | Return tăng, thường dao động mạnh |

**Ánh xạ nhanh:** Dataset → Environment (replay buffer nếu off-policy) · Model $f_\theta(x)$ → Policy $\pi_\theta(s)$ hoặc $Q_\theta(s,a)$ · Epoch → Episode · Loss → TD/Bellman error · Test accuracy → Average return.

---

## 3. Dynamic Programming (model-based planning)

> DP không dùng samples trực tiếp và không có episode: nó chạy trên model $(\hat{P},\hat{R})$ đã có.

**Value Iteration**

$$V_{k+1}(s)=\max_a\sum_{s'}\hat{P}(s' \mid s,a)\big[\hat{R}(s,a)+\gamma V_k(s')\big]$$

$$\pi(s)=\arg\max_a\sum_{s'}\hat{P}(s' \mid s,a)\big[\hat{R}(s,a)+\gamma V(s')\big]$$

Dừng khi $\max_s|V_{k+1}(s)-V_k(s)|<\varepsilon$.

**Policy Evaluation**

$$V_{k+1}(s)=\sum_{s'}\hat{P}(s' \mid s,\pi(s))\big[\hat{R}(s,\pi(s))+\gamma V_k(s')\big]$$

$$V^\pi=R_\pi+\gamma P_\pi V^\pi\;\Rightarrow\;V^\pi=(I-\gamma P_\pi)^{-1}R_\pi$$

**Policy Iteration:** lặp Evaluation (tính $V^\pi$) rồi Improvement ($\pi'=\arg\max_a\sum_{s'}\hat{P}[\hat{R}+\gamma V^\pi]$), dừng khi $\pi'=\pi$.

| | VI | PI |
|---|---|---|
| Số vòng ngoài | Nhiều | Ít |
| Chi phí mỗi vòng | 1 sweep, $O(\lvert A\rvert\cdot\text{nnz})$ | PE đầy đủ (nhiều sweep hoặc $O(S^3)$) |
| Hội tụ | Tiệm cận | Chính xác, hữu hạn bước |

VI là trường hợp riêng của PI khi PE chỉ chạy 1 sweep (modified policy iteration).

---

## 4. Vòng đời dự án RL

Vòng lõi: quan sát $s_t$ → chọn $a_t=\pi(s_t)$ → env trả $r_t,s_{t+1}$ → cập nhật → lặp.

1. **Định nghĩa MDP** ($S,A,R,\gamma$, terminal/truncated). Reward sai thì agent học sai.
2. **Dựng môi trường** (`gymnasium`, seed, wrapper).
3. **Chọn hướng giải**

| Tình huống | Chọn |
|---|---|
| Có/ước lượng được model, state rời rạc nhỏ | DP: VI, PI |
| Không có model, state rời rạc | Q-learning, SARSA |
| State liên tục, action rời rạc | DQN |
| Action liên tục | PPO, SAC, DDPG |
| Chỉ có log cũ | Offline RL |

4. **Thu thập kinh nghiệm** (random/behavior policy hoặc policy đang học với exploration; replay buffer nếu off-policy).
5. **Học** (planning trên model hoặc learning từ tương tác).
6. **Đánh giá** (tắt exploration, ≥100 episodes, nhiều seed, so baseline Random).
7. **Tinh chỉnh và triển khai** ($\gamma$, lr, reward shaping, kiến trúc; đóng gói `obs → action`).

**Thư viện:** `gymnasium`, `stable-baselines3`, `CleanRL`, `PyTorch`, `TensorBoard`/`wandb`, `numpy`, `scipy.sparse`.

Khác DL: không có bước "chuẩn bị dataset" riêng, dữ liệu sinh ra trong lúc học nên bước 4, 5, 6 lặp xen kẽ.

---

## 5. Pipeline huấn luyện

```
config → seed → tạo env → khởi tạo agent
→ [ rollout → lưu buffer → update → log ]  (lặp)
→ eval định kỳ (tắt exploration) → checkpoint → chọn best model
```

| Bước | Việc làm |
|---|---|
| Config | Gom hyperparameter ($\gamma$, lr, $\varepsilon$, batch, bins...) vào 1 file YAML/dict |
| Seed | `random`, `numpy`, `torch`, `env.reset(seed=)` |
| Env | `gymnasium`, wrapper, vectorized env nếu cần |
| Rollout | Agent tương tác, có exploration |
| Update | Tabular: cập nhật bảng. DQN/PPO: gradient step |
| Eval | Env riêng, ≥10–100 episodes, deterministic |
| Checkpoint | Lưu định kỳ và lưu riêng bản best theo eval return |

**Thư viện:** `stable-baselines3` (`EvalCallback`, `CheckpointCallback`), `TensorBoard`/`wandb`, `PyYAML`.

## 6. Pipeline inference

```
load model + (config, preprocessing) → env.reset
→ lặp: obs → tiền xử lý → policy → action → env.step
```

- Dùng **đúng tiền xử lý lúc train** (discretizer, normalize). Sai chỗ này là lỗi phổ biến nhất.
- Tắt exploration: $\arg\max$ (tabular) hoặc `deterministic=True` (SB3).
- Triển khai: đóng gói `act(obs) -> action`, export ONNX/TorchScript nếu dùng mạng, log return khi chạy thật.

## 7. Vấn đề nhỏ

### Resume / checkpoint
- Lưu: trọng số, optimizer, bước hiện tại, replay buffer (off-policy), RNG state.
- SB3: `model.save()`, `model.save_replay_buffer()`, load rồi `learn(..., reset_num_timesteps=False)`.
- Tabular: lưu `V`, `π`, bảng đếm bằng `np.save`/`.npz`.

### Dễ quên nhưng quan trọng
- Lưu thống kê normalize (`VecNormalize`, bounds của discretizer) cùng model.
- Reproducibility: ghi version thư viện, seed, git commit.
- Chạy 3–5 seed, báo mean ± std.
- Best model ≠ model cuối (return có thể tụt).
- Eval tách khỏi train, không kết luận từ return lúc exploration.
- Early stopping khi eval return đạt ngưỡng.
- Log đủ: return, độ dài episode, loss, $\varepsilon$, $\max|\Delta V|$.
- Reward scaling/clipping nếu reward lớn.
- Truncated ≠ terminated: chỉ đặt $V=0$ khi terminated thật.

### Cấu trúc code gợi ý
`train.py` (có `--resume`), `evaluate.py`, `infer.py` dùng chung 1 file config và 1 module tiền xử lý. Viết sẵn `evaluate(policy_fn, env, n_episodes, seed)` dùng chung cho mọi thuật toán.


## 8. Detail
### Return $G_t$
| Return $G_t=\sum_k \gamma^k r_{t+k}$ | Tổng thưởng chiết khấu |

**What:** tổng thưởng nhận được từ bước $t$ trở đi, trong một lần chơi cụ thể. Thưởng càng xa càng bị nhân $\gamma$ nhỏ đi.

**Example:** Số thật (CartPole, $r=+1$ mỗi bước, $\gamma=0.99$):
 - Sống 22 bước (random) → $G\approx 19.8$
- Sống 500 bước → $G\approx 99.3$
- Trần lý thuyết: $1/(1-\gamma)=100$

### Value $V^\pi(s)$
là "con số độ tốt"  

What: return trung bình nếu bắt đầu ở state $s$ rồi chơi theo policy $\pi$.

$G_t$ = 1 lần chơi. $V$ = trung bình vô số lần chơi.
Ví dụ: gậy thẳng gần tâm thì $V$ cao (còn sống lâu). Sát biên $12^\circ$ thì $V$ thấp.

---

## 9. Phân loại bài toán & thành phần RL

### 9.1. Loại bài toán (Setting)

| Setting | Đặc điểm |
| :--- | :--- |
| Bandit | Chỉ 1 bước, không có state (ví dụ chọn quảng cáo) |
| Contextual bandit | 1 bước, có state/ngữ cảnh |
| MDP | Nhiều bước, có state, thấy đủ state (Lab 1, 2) |
| POMDP | Chỉ thấy một phần state |
| Multi-agent | Nhiều agent: hợp tác, đối kháng, hỗn hợp |
| Offline RL | Chỉ có dữ liệu cũ, không tương tác thêm |
| Imitation / Inverse RL | Học bắt chước hoặc suy ra reward từ chuyên gia |

### 9.2. Môi trường (Environment)

| Trục | Loại | Ví dụ |
| :--- | :--- | :--- |
| State | Rời rạc / Liên tục | FrozenLake / CartPole |
| Action | Rời rạc / Liên tục | 4 hướng / lực đẩy robot |
| Quan sát | Đầy đủ / Một phần | MDP / POMDP |
| Chuyển trạng thái | Tất định / Ngẫu nhiên | CartPole (gần tất định) / FrozenLake `is_slippery=True` |
| Kết thúc | Episodic / Continuing | Có đích hoặc thất bại / chạy mãi (điều khiển nhiệt độ) |
| Tính chất theo thời gian | Dừng (stationary) / Thay đổi | Luật cố định / luật đổi theo thời gian |
| Số agent | Single / Multi | Lab 1, 2 / game nhiều người |
| Model | Biết trước / Không biết | DP có $\hat{P}$ / Q-learning |

### 9.3. Agent

| Trục | Loại | Thuật toán ví dụ |
| :--- | :--- | :--- |
| Có model? | Model-based / Model-free | VI, PI / Q-learning |
| Học cái gì | Value-based / Policy-based / Actor-Critic | Q-learning / REINFORCE / PPO |
| Học từ đâu | On-policy / Off-policy | SARSA / Q-learning |
| Cách cập nhật | DP / MC / TD | Có model / cuối episode / từng bước |
| Cách biểu diễn | Tabular / Function approximation | Q-table / DQN |

### 9.4. Reward

| Trục | Loại | Ví dụ |
| :--- | :--- | :--- |
| Độ dày | Dense (nhiều) / Sparse (thưa) | CartPole `+1` mỗi bước / FrozenLake chỉ `+1` ở đích |
| Thời điểm | Tức thời / Trễ (delayed) | Thưởng chỉ khi thắng ván cờ |
| Dấu | Dương / Âm (phạt, chi phí mỗi bước) | Rơi lỗ `-1`, mỗi bước `-1` |
| Nguồn | Extrinsic (từ môi trường) / Intrinsic (tò mò, tự sinh) | Điểm game / thưởng khi thăm state mới |
| Thiết kế | Thô / Shaped (thêm thưởng dẫn đường) | Thưởng khi tiến gần đích |
| Số mục tiêu | Vô hướng / Đa mục tiêu | Nhanh và an toàn và tiết kiệm |
| Nguồn gốc | Tự thiết kế / Học từ con người | RLHF, Inverse RL |

### 9.5. Policy

| Trục | Loại | Ghi chú |
| :--- | :--- | :--- |
| Hình thức | Tất định $\pi(s)=a$ / Ngẫu nhiên $\pi(a\mid s)$ | Ngẫu nhiên giúp khám phá |
| Cách chọn khi học | Greedy / $\varepsilon$-greedy / Softmax | Greedy dùng khi triển khai |
| Vai trò | Behavior ($b$) / Target ($\pi$) | On/off-policy |
| Biểu diễn | Bảng / Có tham số $\pi_\theta$ (mạng) | Tabular / PPO |
| Action liên tục | Phân phối Gaussian | SAC, PPO |
| Phụ thuộc | Chỉ vào state hiện tại (Markov) / vào lịch sử (cần RNN) | POMDP |

### 9.6. Đối chiếu Lab 1 & Lab 2

| Trục | CartPole (Lab 1) | FrozenLake (Lab 2) |
| :--- | :--- | :--- |
| State | Liên tục (phải chia bins) | Rời rạc |
| Action | Rời rạc (2) | Rời rạc (4) |
| Chuyển trạng thái | Gần tất định | Ngẫu nhiên (khi trơn) |
| Reward | Dense (`+1`/bước) | Sparse (`+1` ở đích) |
| Kết thúc | Episodic | Episodic |
| Agent | Model-based DP | Model-free TD (off/on-policy) |
| Biểu diễn | Tabular (sau rời rạc hóa) | Tabular |
