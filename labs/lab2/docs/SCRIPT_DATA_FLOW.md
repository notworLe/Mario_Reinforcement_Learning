# Lab 2 — Sổ Soi Biến Luồng Code (`SCRIPT_DATA_FLOW.md`)

- **Motivation/Background**: Đọc docstring giúp hiểu ý tưởng, nhưng khi debug code RL cần thấy trực tiếp `shape`, `dtype` và giá trị thật của từng biến khi đi qua từng khâu của ML Pipeline.
- **Purpose**: Cung cấp ảnh chụp kiểu cửa sổ **Debugger Watch** xuyên suốt toàn bộ 10 file trong `labs/lab2/scripts/` (Tầng 1 ML Pipeline: `config` → `model` → `algorithm` → `train` → `eval` → `inference` → `visualization`; Tầng 2 Phase: `phase1` → `main`) trên đúng 1 lần chạy cố định (`frozenlake_4x4_slippery.yaml`: `episodes = 10,000`, `alpha = 0.1`, `gamma = 0.99`, `eps = 1.0 -> 0.01`, `decay = 0.9995`, `seed = 248`, bám theo 2 trạng thái ví dụ `s = 0` và `s = 14`; kèm đối chiếu `frozenlake_4x4_det.yaml`).
- **Overview Pipeline**: `main.py --phase 1` → `phase1.py` → `config.py` (`env` thay `dataset` online) → `train.py` (`algorithm.py` + `model.py` → `q_table.npy`) → `eval.py` (Random vs Greedy) → `inference.py` (1 ván mẫu) → `visualization.py` (bảng & 3 ảnh `.png`).
- **Detailed Plan**: §0 Ánh xạ ML Pipeline & Config · §1 `config.py` · §2 `model.py` (`QTable`) · §3 `algorithm.py` · §4 `train.py` · §5 `eval.py` · §6 `inference.py` & `fronze_lake.py` · §7 `visualization.py` · §8 `phase1.py` & `main.py` (Điều phối Phase).
- **References**: [frozenlake_4x4_slippery.yaml](../configs/frozenlake_4x4_slippery.yaml), [frozenlake_4x4_det.yaml](../configs/frozenlake_4x4_det.yaml), [config.py](../scripts/config.py), [model.py](../scripts/model.py), [algorithm.py](../scripts/algorithm.py), [train.py](../scripts/train.py), [eval.py](../scripts/eval.py), [inference.py](../scripts/inference.py), [visualization.py](../scripts/visualization.py), [phase1.py](../scripts/phase1.py), [main.py](../scripts/main.py), [fronze_lake.py](../scripts/fronze_lake.py), [PHASES.md](PHASES.md), [CODE_ARCHITECTURE.md](CODE_ARCHITECTURE.md), [REQUIREMENT.md](REQUIREMENT.md), [FINAL_REPORT.md](FINAL_REPORT.md).
- **Created**: 2026-12-27T19:23:00+07:00
- **Last Updated**: 2026-12-27T20:10:00+07:00

`[STATUS: ACTIVE]`

---

## Table of Contents

- [0. Ánh xạ ML Pipeline, Mạch Biến Tổng & Config](#0-ánh-xạ-ml-pipeline-mạch-biến-tổng--config)
- [1. `config.py` — Cấu Hình YAML, Env Online & Đường Dẫn Output](#1-configpy--cấu-hình-yaml-env-online--đường-dẫn-output)
- [2. `model.py` — `QTable` (Trọng Số & Lưu/Nạp `.npy`)](#2-modelpy--qtable-trọng-số--lưunạp-npy)
- [3. `algorithm.py` — Lõi Thuật Toán (`epsilon_greedy`, `q_learning`)](#3-algorithmpy--lõi-thuật-toán-epsilon_greedy-q_learning)
- [4. `train.py` — Giai Đoạn Huấn Luyện & Lưu Checkpoint](#4-trainpy--giai-đoạn-huấn-luyện--lưu-checkpoint)
- [5. `eval.py` — Giai Đoạn Đánh Giá (`evaluate_policy`)](#5-evalpy--giai-đoạn-đánh-giá-evaluate_policy)
- [6. `inference.py` & `fronze_lake.py` — Suy Luận Thực Chiến & Demo Env](#6-inferencepy--fronze_lakepy--suy-luận-thực-chiến--demo-env)
- [7. `visualization.py` — In Bảng Console & Sinh 3 Biểu Đồ PNG](#7-visualizationpy--in-bảng-console--sinh-3-biểu-đồ-png)
- [8. `phase1.py` & `main.py` — Điều Phối Chạy Theo Phase](#8-phase1py--mainpy--điều-phối-chạy-theo-phase)

---

## 0. Ánh xạ ML Pipeline, Mạch Biến Tổng & Config

| Khâu ML Pipeline | File trong Lab 2 | Vai trò trong Online Tabular RL (`FrozenLake-v1`) |
|---|---|---|
| **Config** *(hạ tầng)* | [config.py](../scripts/config.py) | Nạp YAML, khởi tạo `env`, trả về `output_dir` và `q_table.npy`. |
| **Dataset** | *(Không tách file)* | **Online RL** không có tập dữ liệu tĩnh — chính `env.step(a)` sinh trải nghiệm `(s, a, r, s')` trực tiếp khi train. |
| **Preprocessing** | *(Không tách file)* | State của FrozenLake đã là số nguyên rời rạc `0..15` (`Discrete(16)`), không cần rời rạc hóa hay chuẩn hóa như CartPole Lab 1. |
| **Model** | [model.py](../scripts/model.py) | `QTable` — ma trận trọng số `Q (16, 4)` + `save()` / `load()` file `.npy`. |
| **Core Algorithm** *(ngoại lệ)* | [algorithm.py](../scripts/algorithm.py) | Lõi `epsilon_greedy` & `q_learning` (tách riêng để Bài 2 thêm `sarsa` vào cùng chỗ). |
| **Train** | [train.py](../scripts/train.py) | Train `QTable`, lưu `q_table.npy`, gọi `visualization.py` lưu 2 biểu đồ train. |
| **Eval** | [eval.py](../scripts/eval.py) | Nạp `q_table.npy`, đo định lượng Random vs Greedy trên `N` ván (hoặc `--random-only`), lưu `eval_comparison.png`. |
| **Inference** | [inference.py](../scripts/inference.py) | Nạp `q_table.npy`, chạy thử `1+` ván thực chiến (`argmax Q`), in quỹ đạo từng bước, hỗ trợ `--render`. |
| **Visualization** | [visualization.py](../scripts/visualization.py) | In bảng Q / lưới `pi*(s)` ra console và vẽ 3 biểu đồ PNG. |
| **Phase 1 & Orchestrator** | [phase1.py](../scripts/phase1.py), [main.py](../scripts/main.py) | Gom trọn Bài 1 vào 1 lệnh `main.py --phase 1` với log tóm tắt nhanh (giữ khung chờ Phase 2 & 3). |
| **Demo ngoài luồng** | [fronze_lake.py](../scripts/fronze_lake.py) | Script demo 1 ván trực quan `render_mode="human"` ban đầu (giữ nguyên). |

```text
frozenlake_4x4_slippery.yaml  (YAML)
  └─► train.py     -> config.make_env() -> algorithm.q_learning() -> model.QTable.save("q_table.npy")
                                                                 └─► visualization: learning_curve.png, q_policy_heatmap.png
  └─► eval.py      -> model.QTable.load("q_table.npy") -> evaluate_policy() -> Random 0.8% vs Greedy 73.6%
                                                                 └─► visualization: eval_comparison.png
  └─► inference.py -> model.QTable.load("q_table.npy") -> run_episode() -> Step 1..14 -> GOAL (+1.0)
```

```python
# Giá trị thực nạp từ configs/frozenlake_4x4_slippery.yaml (train.py:29)
seed          = 248
env           = {"id": "FrozenLake-v1", "map_name": "4x4", "is_slippery": True}
episodes      = 10_000
alpha         = 0.1        # tốc độ học (learning rate)
gamma         = 0.99       # hệ số chiết khấu (discount factor)
eps_start     = 1.0        # 100% ngẫu nhiên ở đầu train
eps_min       = 0.01       # giữ lại tối thiểu 1% khám phá
eps_decay     = 0.9995     # giảm theo hàm mũ sau mỗi episode
log_every     = 1_000      # ghi 1 dòng history mỗi 1,000 episode -> 10 dòng
eval_episodes = 500        # đánh giá Greedy vs Random trên 500 thế cờ cố định
output        = {"dir": "outputs/frozenlake_4x4_slippery", "ma_window": 500}
```

```text
# Quy ước đánh số state 0..15 trên bản đồ FrozenLake 4x4 (s = row * 4 + col)
# Action: 0=Left (L), 1=Down (D), 2=Right (R), 3=Up (U)
[ 0:S |  1:F |  2:F |  3:F ]
[ 4:F |  5:H |  6:F |  7:H ]
[ 8:F |  9:F | 10:F | 11:H ]
[12:H | 13:F | 14:F | 15:G ]   <- Sổ soi này bám sát s=0 (xuất phát) và s=14 (ngay sát đích G=15)
```

---

## 1. `config.py` — Cấu Hình YAML, Env Online & Đường Dẫn Output

### Hằng số & RNG dùng chung — [src/config.py:3](../../../src/config.py#L3), [config.py:13](../scripts/config.py#L13)
- **Used by:** `algorithm.py:6`, `eval.py:8`, `train.py:5`, `inference.py:4`, `visualization.py:9`, `render_random_hud.py:16`

```python
# root/src/config.py (dùng chung toàn repo — không cần truyền rng qua tham số hàm)
DEFAULT_SEED = 248                                        # int
RNG          = np.random.default_rng(248)                 # Generator toàn cục
get_rng()    -> np.random.Generator                       # luôn lấy RNG hiện tại
set_seed(s)  -> np.random.Generator                       # đặt lại seed cho RNG toàn cục

# labs/lab2/scripts/config.py (tự thêm REPO_ROOT vào sys.path và re-export DEFAULT_SEED, get_rng, set_seed)
LAB2_ROOT           = Path("D:/.../labs/lab2")
DEFAULT_CONFIG_PATH = Path("D:/.../labs/lab2/configs/frozenlake_4x4_slippery.yaml")
ACTION_ARROWS       = {0: "L", 1: "D", 2: "R", 3: "U"}   # dict[int, str]
```

### `load_config(config_path=None)` — [config.py:18](../scripts/config.py#L18)
- **Used by:** `phase1.py:22`, `train.py:118`, `eval.py:176`, `inference.py:120`

```python
IN:  config_path = None                                     # mặc định dùng DEFAULT_CONFIG_PATH
OUT (dict):
  {
    "seed": 248,
    "env":   {"id": "FrozenLake-v1", "map_name": "4x4", "is_slippery": True},
    "train": {
      "algorithm": "q_learning", "episodes": 10000, "alpha": 0.1, "gamma": 0.99,
      "eps_start": 1.0, "eps_min": 0.01, "eps_decay": 0.9995, "log_every": 1000,
    },
    "eval":   {"episodes": 500},
    "output": {"dir": "outputs/frozenlake_4x4_slippery", "ma_window": 500},
    "_config_path": "D:\\...\\labs\\lab2\\configs\\frozenlake_4x4_slippery.yaml",
  }
```

### `make_env(cfg, render_mode=None)` — [config.py:33](../scripts/config.py#L33)
- **Used by:** `train.py:25`, `eval.py:88`, `inference.py:78`

```python
IN:   cfg = dict,  render_mode = None | "human"
OUT:  TimeLimit<OrderEnforcing<PassiveEnvChecker<FrozenLakeEnv<FrozenLake-v1>>>>
      # env.observation_space = Discrete(16) (.n=16) | env.action_space = Discrete(4) (.n=4)
      # env.spec.max_episode_steps = 100 (4x4)       | env.unwrapped.desc = shape (4, 4), |S1
```

### `get_output_dir(cfg)` & `get_model_path(cfg)` — [config.py:50](../scripts/config.py#L50), [config.py:64](../scripts/config.py#L64)
- **Used by:** `train.py:51`, `train.py:69`, `eval.py:110`, `eval.py:135`, `inference.py:70`

```python
get_output_dir(cfg) -> Path("D:/.../labs/lab2/outputs/frozenlake_4x4_slippery")
get_model_path(cfg) -> Path("D:/.../labs/lab2/outputs/frozenlake_4x4_slippery/q_table.npy")
```

---

## 2. `model.py` — `QTable` (Trọng Số & Lưu/Nạp `.npy`)

### `QTable` — [model.py:6](../scripts/model.py#L6)
- **Used by:** `algorithm.py:82`, `train.py:51`, `eval.py:115`, `inference.py:75`, `visualization.py:30`

```python
# __init__(p_intStateCount=16, p_intActionCount=4)  [model.py:17]
IN:   p_intStateCount = 16,  p_intActionCount = 4
VARS: self.Q = zeros((16, 4), dtype=float64)    # ma trận trọng số Q(s, a): 16 trạng thái x 4 hành động

# update(state, action, td_target, alpha)  [model.py:50]
# Ví dụ thực tế tại LẦN THẮNG ĐẦU TIÊN (episode 44, s=14, a=2 -> s'=15, r=1, terminated=True):
IN:   state = 14,  action = 2,  td_target = 1.0,  alpha = 0.1
VARS: td_error = 1.0 - 0.0 = 1.0
      self.Q[14, 2] = 0.0 + 0.1 * 1.0 = 0.1000  # cập nhật in-place
OUT:  None

# max_value(state) [model.py:39] & best_action(state) [model.py:28] — sau 10,000 ep (slippery):
Q[0]  = [0.5887, 0.5206, 0.5013, 0.4933]  -> best_action(0)  = 0 (L),  max_value(0)  = 0.5887
Q[14] = [0.7168, 0.9297, 0.7735, 0.7416]  -> best_action(14) = 1 (D),  max_value(14) = 0.9297
Q[5], Q[15] = [0.0, 0.0, 0.0, 0.0]        -> ô kết thúc (H/G) không bao giờ lấy action thật

# save(path) [model.py:67] & QTable.load(path) [model.py:81]
q_table.save(".../q_table.npy")  -> ghi ndarray (16, 4) float64 (~256 bytes payload + header), trả về Path
QTable.load(".../q_table.npy")   -> nạp lại đối tượng QTable y hệt để chạy eval.py & inference.py độc lập
```

---

## 3. `algorithm.py` — Lõi Thuật Toán (`epsilon_greedy`, `q_learning`)

### `epsilon_greedy(Q, state, epsilon)` — [algorithm.py:8](../scripts/algorithm.py#L8)
- **Used by:** `algorithm.py:98`

```python
IN (3 đầu vào — `rng` tự động lấy qua `get_rng()` từ `root/src/config.py`):
  Q       = q_table hoặc q_table.Q              # QTable | ndarray (16, 4), float64 (truyền cả 2 kiểu đều chạy được)
  state   = 14                                  # int ∈ 0..15 lấy từ env.reset() / env.step()
  epsilon = 0.0 .. 1.0                          # float: tỉ lệ đi bừa (1.0 = random hết, 0.0 = greedy hết)

VARS & OUT (1 số nguyên action ∈ {0: L, 1: D, 2: R, 3: U} để truyền vào env.step(action)):
  rng = get_rng()                               # lấy bộ sinh số ngẫu nhiên dùng chung ở root/src/config.py

  # Case 1 — Khám phá (rng.random() < epsilon, vd đầu train epsilon=1.0):
  OUT -> int(rng.integers(4))                   # vd ep=1, step=1 -> 3 (Up)

  # Case 2 — Khai thác lúc Q còn toàn 0.0 (vd state=0, Q[0] = [0., 0., 0., 0.]):
  q_values     = array([0., 0., 0., 0.])        # shape (4,), float64
  best_actions = array([0, 1, 2, 3])            # cả 4 cột hòa max -> bốc ngẫu nhiên 1 trong 4 (tránh thiên vị 0)
  OUT -> int(rng.choice(best_actions))          # vd -> 2 (Right)

  # Case 3 — Khai thác sau khi đã học (vd state=14, Q[14] = [0.7168, 0.9297, 0.7735, 0.7416]):
  q_values     = array([0.7168, 0.9297, 0.7735, 0.7416])
  best_actions = array([1])                     # chỉ cột 1 (Down) đạt max 0.9297
  OUT -> 1                                      # int (Down)
```

### `q_learning(env, ...)` — [algorithm.py:47](../scripts/algorithm.py#L47)
- **Used by:** `train.py:37`

```python
IN:
  env = FrozenLake-v1 (4x4, is_slippery=True),  n_episodes = 10_000,  alpha = 0.1,  gamma = 0.99
  eps_start = 1.0,  eps_min = 0.01,  eps_decay = 0.9995,  seed = 248,  log_every = 1_000

VARS (dấu vết thực tế trong vòng lặp):
  # Episode 1 (seed=249, eps=1.0):
  reset(seed=249) -> state = 0 (int), info = {"prob": 1}
  step 1: s=0, a=3(U) -> ns=0, r=0, term=False, trunc=False, info={"prob": 0.3333}
  step 2: s=0, a=2(R) -> ns=0, r=0, term=False, trunc=False, info={"prob": 0.3333}
  step 3: s=0, a=3(U) -> ns=1, r=0, term=False, trunc=False, info={"prob": 0.3333}  # trượt sang ô 1

  # Lần đầu tiên bảng Q thoát khỏi 0.0 — Episode 44 (eps=0.9787):
  s = 14, a = 2(R) -> ns = 15 (G), r = 1, term = True
  best_next_q = 0.0  ->  td_target = 1.0  ->  Q[14, 2]: 0.0000 -> 0.1000  |  episode_rewards[43] = 1.0

  # Các mốc history (log_every = 1,000):
  ep =  1000: eps = 0.6065, win_rate =  3.1%, avg_steps =  9.0, max_delta_q = 0.6130
  ep =  5000: eps = 0.0820, win_rate = 38.4%, avg_steps = 30.5, max_delta_q = 0.2540
  ep = 10000: eps = 0.0100, win_rate = 70.6%, avg_steps = 42.4, max_delta_q = 0.2236

OUT (tuple[QTable, list[dict], np.ndarray]):
  q_table         = QTable (Q shape (16, 4), float64)
  history         = list[dict], len = 10
  episode_rewards = ndarray shape (10000,), float64  (0.0 hoặc 1.0 mỗi episode)
```

---

## 4. `train.py` — Giai Đoạn Huấn Luyện & Lưu Checkpoint

### `run_train(cfg, ...)` & `main()` — [train.py:9](../scripts/train.py#L9), [train.py:111](../scripts/train.py#L111)
- **Used by:** `phase1.py:37`, `train.py:119`
- **Chạy thử:**
  - Mặc định (băng trơn): `python labs/lab2/scripts/train.py`
  - Không trơn: `python labs/lab2/scripts/train.py --config labs/lab2/configs/frozenlake_4x4_det.yaml`

```python
run_train(cfg, save_plots=True, verbose=True) -> dict
  1. make_env(cfg)                            -> env (FrozenLake-v1)
  2. q_learning(env, ...)                     -> q_table (16x4), history (len=10), episode_rewards (10000,)
  3. q_table.save(get_model_path(cfg))        -> lưu checkpoint outputs/<run>/q_table.npy
  4. (nếu verbose) in tiến trình + print_q_table + print_policy_grid
  5. (nếu save_plots) plot_learning_curve + plot_q_policy_heatmap -> 2 ảnh PNG
  OUT: {"q_table", "history", "episode_rewards", "elapsed", "model_path", "plots"}
```

---

## 5. `eval.py` — Giai Đoạn Đánh Giá (`evaluate_policy`)

### `evaluate_policy(...)` & `run_eval(...)` — [eval.py:12](../scripts/eval.py#L12), [eval.py:68](../scripts/eval.py#L68)
- **Used by:** `phase1.py:41`, `eval.py:92`, `eval.py:118`, `eval.py:119`, `eval.py:177`
- **Chạy thử:**
  - Chấm model vs Random: `python labs/lab2/scripts/eval.py`
  - Chỉ đo Random Baseline (`seed=248`): `python labs/lab2/scripts/eval.py --random-only`

```python
IN:   env = FrozenLake-v1,  q_table = None (Random) | QTable.load("q_table.npy"),  n_episodes = 500,  seed = 100_248

VARS (phân loại cuối mỗi ván):
  reward > 0       -> wins += 1, win_steps.append(steps)   # tới đích G
  elif terminated  -> holes += 1                           # rơi lỗ H
  else             -> truncated_count += 1                 # chạm giới hạn 100 bước

OUT (dict[str, int | float]):
  # --random-only (seed=248, 500 ep):
  {"episodes": 500, "win_rate": 2.2,  "hole_rate": 97.8, "trunc_rate": 0.0,  "avg_steps_all": 7.61,   "avg_steps_win": 10.1818}

  # So sánh đối chứng cùng bộ seed=100_248..100_747 (500 ep):
  random_eval = {"episodes": 500, "win_rate": 0.8,  "hole_rate": 99.2, "trunc_rate": 0.0,  "avg_steps_all": 7.164,  "avg_steps_win": 12.5}
  greedy_eval = {"episodes": 500, "win_rate": 73.6, "hole_rate": 15.4, "trunc_rate": 11.0, "avg_steps_all": 43.958, "avg_steps_win": 36.8424}

# Sau khi in bảng so sánh, gọi visualization.plot_eval_comparison() -> outputs/<run>/eval_comparison.png
```

---

## 6. `inference.py` & `fronze_lake.py` — Suy Luận Thực Chiến & Demo Env

### `run_episode(...)` & `run_inference(...)` — [inference.py:8](../scripts/inference.py#L8), [inference.py:51](../scripts/inference.py#L51)
- **Used by:** `phase1.py:47`, `inference.py:86`, `inference.py:121`
- **Chạy thử:**
  - Suy luận 1 ván (in quỹ đạo): `python labs/lab2/scripts/inference.py`
  - Xem trực tiếp bằng cửa sổ Pygame: `python labs/lab2/scripts/inference.py --render --episodes 3`
  - Không trơn: `python labs/lab2/scripts/inference.py --config labs/lab2/configs/frozenlake_4x4_det.yaml`

```python
IN:   env = FrozenLake-v1,  q_table = QTable.load("q_table.npy"),  seed = 100_248

OUT (dict — kết quả chạy thực tế):
  # Deterministic (frozenlake_4x4_det.yaml, seed=100248):
  {
    "seed": 100248, "steps": 6, "total_reward": 1.0, "outcome": "GOAL",
    "trajectory": [(0,2,1,0.0), (1,2,2,0.0), (2,1,6,0.0), (6,1,10,0.0), (10,1,14,0.0), (14,2,15,1.0)],
  }
  # Slippery (frozenlake_4x4_slippery.yaml, seed=100248):
  {
    "seed": 100248, "steps": 14, "total_reward": 1.0, "outcome": "GOAL",
    "trajectory": [(0,0,0,0.0), (0,0,0,0.0), (0,0,4,0.0), ..., (14,1,15,1.0)],  # len = 14
  }
```

### `fronze_lake.py` — [fronze_lake.py:1](../scripts/fronze_lake.py#L1)
- Script demo độc lập (ngoài luồng pipeline): chạy 1 ván ngẫu nhiên với `render_mode="human"` để quan sát `FrozenLake-v1`.

---

## 7. `visualization.py` — In Bảng Console & Sinh 3 Biểu Đồ PNG

### Hàm hiển thị console — [visualization.py:14](../scripts/visualization.py#L14), [visualization.py:35](../scripts/visualization.py#L35)
- **Used by:** `train.py:64`, `train.py:65`

```python
# print_q_table(env, q_table)     -> in 16 dòng x 4 cột Q(s,a) + cột Best
# print_policy_grid(env, q_table) -> in lưới 4x4 mũi tên pi*(s):
#   Slippery (is_slippery=True):           Deterministic (is_slippery=False):
#    0:L  |  1:U  |  2:U  |  3:U            0:R  |  1:R  |  2:D  |  3:L
#    4:L  |   H   |  6:R  |   H             4:U  |   H   |  6:D  |   H
#    8:U  |  9:D  | 10:L  |   H             8:R  |  9:R  | 10:D  |   H
#     H   | 13:R  | 14:D  |   G              H   | 13:R  | 14:R  |   G
```

> **Ghi chú debug thú vị tại `s = 14` (ngay bên trái đích `G = 15`):**
> - **Không trơn** (`det`): `Q[14] = [0.7775, 0.9642, 1.0000, 0.9162]` → `best = 2 (R)` đi thẳng vào đích (`6` bước).
> - **Băng trơn** (`slippery`): `Q[14] = [0.7168, 0.9297, 0.7735, 0.7416]` → `best = 1 (D)` vì bấm **Down** có `1/3` giữ nguyên `14`, `1/3` trượt phải vào đích `15`, `1/3` trượt trái về `13` (không bao giờ rơi lỗ hay văng ngược lên ô `10`).

### Hàm vẽ biểu đồ PNG — [visualization.py:60](../scripts/visualization.py#L60), [visualization.py:74](../scripts/visualization.py#L74), [visualization.py:147](../scripts/visualization.py#L147), [visualization.py:203](../scripts/visualization.py#L203)
- **Used by:** `train.py:74`, `train.py:78`, `eval.py:137`

```python
moving_average(values=(10000,), window=500) -> ndarray shape (9501,), float64
plot_learning_curve(...)                    -> outputs/<run>/learning_curve.png     (Win MA + Epsilon | max|ΔQ| + Avg steps)
plot_q_policy_heatmap(...)                  -> outputs/<run>/q_policy_heatmap.png   (Heatmap V(s) 4x4 + mũi tên π*(s))
plot_eval_comparison(...)                   -> outputs/<run>/eval_comparison.png    (Cột đôi Random vs Greedy)
```

### Đối chiếu 2 cấu hình YAML đã kiểm chứng trọn luồng `train -> eval -> inference`

| Config | `is_slippery` | Train ep | Model Checkpoint | Greedy Eval Win | Hole / Trunc | Inference Ván 1 (`seed=100248`) | Artifacts |
|---|---|---:|---|---:|---:|---|---|
| [frozenlake_4x4_det.yaml](../configs/frozenlake_4x4_det.yaml) | `False` | 2,000 | [q_table.npy](../outputs/frozenlake_4x4_det/q_table.npy) | **100.0%** (200 ep) | 0.0% / 0.0% | `GOAL` sau `6` bước | [learning_curve](../outputs/frozenlake_4x4_det/learning_curve.png) · [heatmap](../outputs/frozenlake_4x4_det/q_policy_heatmap.png) · [eval](../outputs/frozenlake_4x4_det/eval_comparison.png) |
| [frozenlake_4x4_slippery.yaml](../configs/frozenlake_4x4_slippery.yaml) | `True` | 10,000 | [q_table.npy](../outputs/frozenlake_4x4_slippery/q_table.npy) | **73.6%** (500 ep) | 15.4% / 11.0% | `GOAL` sau `14` bước | [learning_curve](../outputs/frozenlake_4x4_slippery/learning_curve.png) · [heatmap](../outputs/frozenlake_4x4_slippery/q_policy_heatmap.png) · [eval](../outputs/frozenlake_4x4_slippery/eval_comparison.png) |

---

## 8. `phase1.py` & `main.py` — Điều Phối Chạy Theo Phase

### `run_phase1(config_path=None, save_plots=True, verbose=False)` — [phase1.py:7](../scripts/phase1.py#L7)
- **Used by:** `main.py:59`

```python
IN:   config_path = None (mặc định slippery YAML),  save_plots = True,  verbose = False
FLOW: cfg = load_config(...) -> run_train(cfg, verbose=False) -> run_eval(cfg, verbose=False) -> run_inference(cfg, episodes=1, verbose=False)
OUT (dict):
  {"config": cfg, "train": train_res, "eval": eval_res, "inference": sample_episode}
  # Đồng thời in 1 khối log gọn (~11 dòng): [Train], [Eval], [Inference], [Model], [Plots]
```

### `main.py` — [main.py:7](../scripts/main.py#L7), [main.py:19](../scripts/main.py#L19), [main.py:50](../scripts/main.py#L50)
- **Chạy thử:** `python labs/lab2/scripts/main.py --phase 1` *(chọn `--phase 1|2|3|all`, `--config`, `--no-plot`, `--verbose`)*

```python
args.phase == "1" -> run_phase1(...)   # [DONE] Bài 1: Q-learning trên FrozenLake
args.phase == "2" -> run_phase2()      # [PENDING] Bài 2: SARSA & So sánh Q-learning vs SARSA
args.phase == "3" -> run_phase3()      # [PENDING] Phần C: 5 câu phân tích & FINAL_REPORT.md
```
