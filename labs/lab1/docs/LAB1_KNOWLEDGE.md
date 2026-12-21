# Tổng hợp kiến thức RL — Lab 1 (CartPole, MDP, Dynamic Programming)

## 1. Thuật ngữ RL

### Khung bài toán
| Thuật ngữ | Ý nghĩa |
|---|---|
| Agent / Environment | Bộ ra quyết định / thế giới phản hồi |
| State $s$, Action $a$, Reward $r$ | Trạng thái, hành động, phần thưởng tức thời |
| Transition $P(s' \mid s,a)$ | Xác suất sang trạng thái kế tiếp |
| Episode | Một lượt chơi từ đầu đến khi kết thúc |
| Terminated / Truncated | Thất bại thật (gậy đổ) / bị cắt do hết giới hạn bước (500) |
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

## 3. CartPole dưới dạng MDP

- **State:** $s=[x,\dot{x},\theta,\dot{\theta}]\in\mathbb{R}^4$ (liên tục).
- **Action:** $\{0,1\}$ (đẩy trái / phải).
- **Reward:** $+1$ mỗi bước chưa thất bại; return = độ dài episode (tối đa 500).
- **Terminated:** $|x|>2.4$ hoặc $|\theta|>12^\circ$. **Truncated:** đạt 500 bước.
- **Vì sao không phải MDP hữu hạn / chưa áp DP trực tiếp:** state liên tục (vô hạn), DP bảng cần duyệt hữu hạn $s\in S$ và cần bảng $P(s' \mid s,a)$ (đang ẩn trong simulator).

---

## 4. Rời rạc hóa và dựng model từ samples (Phase 2)

### Rời rạc hóa
- Chia mỗi chiều thành $NB$ bins, nén mixed-radix (`np.ravel_multi_index`) → $NB^4$ state thường, cộng 1 state hấp thụ **TERM**.
- **Tăng bins:** $S=NB^4$ tăng mũ 4; sai số rời rạc hóa giảm, nhưng số mẫu trên mỗi cặp $(s,a)$ giảm (thiếu dữ liệu, ô trống).
- **Trade-off:** bias (NB nhỏ, aliasing) vs variance/chi phí (NB lớn, cần $N\propto NB^4$, tốn nnz và thời gian sweep).

### Ước lượng model (tabular MDP / empirical MDP, maximum likelihood)

$$\hat{P}(s' \mid s,a)=\frac{\text{count}(s,a,s')}{\text{count}(s,a)},\qquad \hat{R}(s,a)=\frac{1}{\text{count}(s,a)}\sum r$$

Quy trình: sample 500k $(s,a,r,s')$ → rời rạc hóa → đếm → chia ra $\hat{P},\hat{R}$. Lưu dạng ma trận đếm thưa CSR theo từng action.

### Kết quả Phase 2 (500k mẫu, lấy mẫu uniform)
- Độ phủ lý thuyết: $\lambda=N/(2\cdot NB^4)$, coverage $\approx 1-e^{-\lambda}$.
- Cần $\lambda\ge5$ cho coverage ≈ 99.3%, $\lambda\ge25$ cho không còn ô trống.
- $\hat{R}=1.0$ chính xác; $\hat{P}$ chỉ là xấp xỉ (aliasing ở NB nhỏ, thiếu mẫu ở NB=18).
- Chốt cho Phase 3: **NB=10** (an toàn), **NB=14** (mịn hơn, so sánh song song); loại NB=18.

### Điểm cần cải thiện trong báo cáo Phase 2
- Viết tường minh trả lời 2 câu hỏi mục 4.2 (tăng bins, trade-off).
- Lấy mẫu uniform ≠ thu transitions từ env: nên chạy thêm `--sampling rollout` để so sánh.
- "Aliasing" mới là giả thuyết: kiểm chứng bằng NB lẻ hoặc bin không đều.
- Q2 nên thêm sai số dự đoán 1 bước (TV distance).
- Sửa LaTeX lỗi ở trang 4–5 (ký tự `%` cần `\%`).
- Quy ước xử lý cặp unseen (NB=14 còn ~0.14%) trước khi chạy DP.

---

## 5. Ba thuật toán Dynamic Programming

> DP **không dùng samples trực tiếp** và **không có episode**: samples chỉ dùng một lần để dựng $(\hat{P},\hat{R})$; sau đó DP chạy trên model (**model-based planning**).

### Value Iteration (VI)

$$V_{k+1}(s)=\max_a\sum_{s'}\hat{P}(s' \mid s,a)\big[\hat{R}(s,a)+\gamma V_k(s')\big]$$

$$\pi(s)=\arg\max_a\sum_{s'}\hat{P}(s' \mid s,a)\big[\hat{R}(s,a)+\gamma V(s')\big]$$

Dừng khi $\max_s|V_{k+1}(s)-V_k(s)|<\varepsilon$.

### Policy Evaluation (PE)

$$V_{k+1}(s)=\sum_{s'}\hat{P}(s' \mid s,\pi(s))\big[\hat{R}(s,\pi(s))+\gamma V_k(s')\big]$$

$$V^\pi=R_\pi+\gamma P_\pi V^\pi\;\Rightarrow\;V^\pi=(I-\gamma P_\pi)^{-1}R_\pi$$

### Policy Iteration (PI)
1. **Evaluation:** tính $V^\pi$.
2. **Improvement:** $\pi'(s)=\arg\max_a\sum_{s'}\hat{P}(s' \mid s,a)\big[\hat{R}(s,a)+\gamma V^\pi(s')\big]$.
3. Dừng khi $\pi'=\pi$.

### So sánh

| | VI | PI |
|---|---|---|
| Số vòng ngoài | Nhiều (hàng trăm sweep) | Ít (vài vòng) |
| Chi phí mỗi vòng | 1 sweep, $O(\lvert A\rvert\cdot\text{nnz})$ | PE đầy đủ (nhiều sweep hoặc $O(S^3)$ nếu giải trực tiếp) |
| Hội tụ | Tiệm cận | Chính xác, hữu hạn bước |

- PI nhanh hơn về số vòng; thời gian thực cần đo.
- VI là trường hợp riêng của PI khi PE chỉ chạy 1 sweep (modified policy iteration).
- Vector hóa: $Q(\cdot,a)=\hat{R}(\cdot,a)+\gamma\hat{P}_aV$, $V=\max_aQ$ (mỗi lần = 1 sweep kiểu Jacobi). Quy ước: $V(\text{TERM})=0$.

---

## 6. Cách giải Phase 3

1. **Nạp model:** load CSR, chuẩn hóa hàng, thêm TERM hấp thụ, chọn quy ước cặp unseen (TERM hoặc self-loop) và ghi rõ.
2. **VI:** log số sweep, thời gian, $\max|\Delta V|$ theo sweep.
3. **PI:** log số iteration và **tổng sweep của PE**, thời gian.
4. **So sánh VI vs PI** cho NB ∈ {10, 14}: vòng ngoài, tổng sweep, thời gian, bộ nhớ, % policy giống nhau.
5. **Đánh giá env thật:** obs → discretizer Phase 2 → $\pi(s)$ → action; ≥100 episodes, so với Random (≈22.3 bước).

**Lưu ý:** model từ lấy mẫu uniform nên policy có thể chưa đạt 500; giải thích bằng aliasing và lệch phân phối. Nếu quá thấp, thử NB=14 hoặc lấy mẫu rollout.

**Cấu trúc báo cáo PHASE3.md:** mục tiêu/cấu hình → kết quả VI → kết quả PI → bảng so sánh → DP vs Random → trả lời câu hỏi mục 5 của đề → giới hạn.

### Trả lời nhanh câu hỏi mục 5 của đề
- DP **cần** model của environment.
- Phải ước lượng $\hat{P}$ vì DP cần $P(s' \mid s,a)$ mà simulator không đưa sẵn.
- 100.000 state: còn khả thi nếu $\hat{P}$ thưa và dùng VI/PE lặp; giải trực tiếp $O(S^3)$ thì không.
- Khó với continuous vì không duyệt được toàn bộ state, phải rời rạc hóa hoặc xấp xỉ hàm.
- Ưu: hội tụ có đảm bảo, không cần tương tác thêm. Nhược: cần model chính xác, không scale theo số chiều.

---

## 7. Vòng đời dự án RL (tổng quan)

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
7. **Tinh chỉnh và triển khai** ($\gamma$, lr, reward shaping, bins, kiến trúc; đóng gói `obs → action`).

**Ánh xạ Lab 1:** bước 1–2 = mục 2 của đề; bước 4 = Random Agent và Phase 2; bước 5 = Phase 3; bước 6 = so DP vs Random.

---

## 8. Pipeline huấn luyện

```
config → seed → tạo env → khởi tạo agent
→ [ rollout → lưu buffer → update → log ]  (lặp)
→ eval định kỳ (tắt exploration) → checkpoint → chọn best model
```

| Bước | Việc làm |
|---|---|
| Config | Gom hyperparameter vào 1 file YAML/dict |
| Seed | `random`, `numpy`, `torch`, `env.reset(seed=)` |
| Env | `gymnasium`, wrapper, vectorized env nếu cần |
| Rollout | Agent tương tác, có exploration |
| Update | Tabular: cập nhật bảng. DQN/PPO: gradient step |
| Eval | Env riêng, ≥10–100 episodes, deterministic |
| Checkpoint | Lưu định kỳ và lưu riêng bản best theo eval return |

**Thư viện:** `gymnasium`, `stable-baselines3` (`EvalCallback`, `CheckpointCallback`), `PyTorch`, `TensorBoard`/`wandb`, `PyYAML`, `numpy`, `scipy.sparse`.

## 9. Pipeline inference

```
load model + (config, preprocessing) → env.reset
→ lặp: obs → tiền xử lý → policy → action → env.step
```

- Dùng **đúng tiền xử lý lúc train** (discretizer, normalize). Sai chỗ này là lỗi phổ biến nhất.
- Tắt exploration: $\arg\max$ (tabular) hoặc `deterministic=True` (SB3).
- Lab: `obs → discretizer → state_id → π[state_id] → action`.
- Triển khai: đóng gói `act(obs) -> action`, export ONNX/TorchScript nếu dùng mạng, log return khi chạy thật.

## 10. Vấn đề nhỏ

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
- Early stopping khi eval return đạt ngưỡng (CartPole-v1: 500).
- Log đủ: return, độ dài episode, loss, $\varepsilon$, $\max|\Delta V|$.
- Reward scaling/clipping nếu reward lớn.
- Truncated ≠ terminated: chỉ đặt $V=0$ khi terminated thật.

### Đề xuất cấu trúc code
`train.py` (có `--resume`), `evaluate.py`, `infer.py` dùng chung 1 file config và 1 module tiền xử lý. Viết sẵn `evaluate(policy_fn, env, n_episodes, seed)` dùng chung cho Random, DP và các thuật toán sau.