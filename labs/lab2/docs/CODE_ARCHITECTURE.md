# Lab 2 — Kiến Trúc Code, Cấu Trúc Thư Mục & Hướng Dẫn Sử Dụng (`CODE_ARCHITECTURE.md`)

- **Motivation/Background**: Khi code RL phình to qua nhiều bài (Q-learning, SARSA, quét `eps_decay`, đánh giá, vẽ hình), việc viết dồn vào 1 file rất khó đọc, khó tái sử dụng và dễ sửa chỗ này hỏng chỗ kia.
- **Purpose**: Giải thích **cấu trúc thư mục**, **ngụ ý thiết kế 2 tầng** (ML Pipeline + Phase Orchestration) và **cách sử dụng thực tế** của `labs/lab2/`.
- **References**: [PHASES.md](PHASES.md), [SCRIPT_DATA_FLOW.md](SCRIPT_DATA_FLOW.md), [REQUIREMENT.md](REQUIREMENT.md), [main.py](../scripts/main.py).
- **Created**: 2026-12-27T20:10:00+07:00
- **Last Updated**: 2026-12-27T20:10:00+07:00

`[STATUS: ACTIVE]`

---

## 1. Cấu trúc thư mục (`Folder Structure`)

```text
labs/lab2/
├── configs/                                # Cấu hình thí nghiệm (YAML) — đổi tham số không cần sửa code
│   ├── frozenlake_4x4_slippery.yaml        # Mặc định: băng trơn (stochastic), 10,000 ep train, 500 ep eval
│   └── frozenlake_4x4_det.yaml             # Đối chiếu: không trơn (deterministic), 2,000 ep train, 200 ep eval
│
├── docs/                                   # Tài liệu đề bài, lộ trình, kiến trúc, sổ soi biến & báo cáo
│   ├── Lab2.pdf                            # Đề bài gốc của giảng viên
│   ├── REQUIREMENT.md                      # Bản Markdown chép chuẩn từ Lab2.pdf
│   ├── PHASES.md                           # Chia 3 Phase (Bài 1 / Bài 2 / Phần C) + trạng thái tiến độ
│   ├── CODE_ARCHITECTURE.md                # Tài liệu này: ngụ ý sắp xếp code, folder struct & cách dùng
│   ├── SCRIPT_DATA_FLOW.md                 # Sổ soi biến (Debugger Watch): shape, dtype, giá trị thật từng hàm
│   ├── MONTE_CARLO_REPORT.md               # Báo cáo ngắn gọn bộ thí nghiệm Monte Carlo Control (E1..E5)
│   └── FINAL_REPORT.md                     # Báo cáo tổng hợp cuối cùng của Lab 2
│
├── outputs/                                # Kết quả sinh ra theo từng cấu hình YAML (model + biểu đồ)
│   ├── frozenlake_4x4_slippery/
│   │   ├── q_table.npy                     # Model trọng số Q (16x4 float64) do train.py lưu
│   │   ├── learning_curve.png              # Đường học (Win MA + Epsilon) & hội tụ (max|ΔQ| + Avg steps)
│   │   ├── q_policy_heatmap.png            # Heatmap V(s) 4x4 + mũi tên chính sách tối ưu π*(s)
│   │   └── eval_comparison.png             # Cột đôi so sánh Random Baseline vs Q-learning (Greedy)
│   └── frozenlake_4x4_det/
│       ├── q_table.npy
│       ├── learning_curve.png
│       ├── q_policy_heatmap.png
│       └── eval_comparison.png
│
├── experiments/                            # Dự phòng cho các thí nghiệm mở rộng (vd quét eps_decay ở Phase 2)
│
└── scripts/                                # Mã nguồn tách 2 tầng: Tầng ML Pipeline + Tầng Phase
    ├── config.py                           # [Tầng 1 - Config]        Đọc YAML, tạo env, nối RNG từ `root/src/config.py`
    ├── model.py                            # [Tầng 1 - Model]         Class QTable (trọng số Q + save/load .npy)
    ├── algorithm.py                        # [Tầng 1 - Algorithm]     Lõi epsilon_greedy, q_learning (sau thêm sarsa)
    ├── train.py                            # [Tầng 1 - Train]         run_train() + CLI train độc lập
    ├── eval.py                             # [Tầng 1 - Eval]          evaluate_policy() + run_eval() + CLI eval độc lập
    ├── inference.py                        # [Tầng 1 - Inference]     run_episode() + run_inference() + CLI suy luận/render
    ├── visualization.py                    # [Tầng 1 - Visualization] In bảng Q, lưới π*(s) và vẽ 3 biểu đồ PNG
    ├── phase1.py                           # [Tầng 2 - Phase 1]       Gom đúng luồng Bài 1 + in log tóm tắt nhanh
    ├── main.py                             # [Tầng 2 - Orchestrator]  Điểm chạy trung tâm chọn --phase 1|2|3|all
    ├── fronze_lake.py                      # [Ngoại lệ - Demo]        Script demo 1 ván Pygame ban đầu (giữ nguyên)
    └── use_case/                           # [Demo & Thí nghiệm phụ]  Các kịch bản render HUD & thử nghiệm thuật toán
        ├── render_random_hud.py            # Render FrozenLake (Random Policy) kèm bảng HUD state/action/slip/reward
        ├── MONTE_SCRATH.py                 # Bản scratch tự tập viết Monte Carlo Control
        └── monte_carlo_experiments.py      # Full pipeline thử nghiệm 5 cấu hình Monte Carlo Control (Train/Eval/Plot)
```

---

## 2. Ngụ ý thiết kế — Tại sao lại sắp xếp như vậy?

Code trong `scripts/` được thiết kế theo **kiến trúc 2 tầng** để vừa chuẩn tư duy **ML Pipeline** ngoài thực tế, vừa bám sát **từng phần của đề bài Lab 2**:

```text
           [Tầng 2: Điều phối theo Đề bài]
   main.py ──► phase1.py   (sau thêm phase2.py, phase3.py)
                  │
                  ▼  (chỉ gọi lại hàm, KHÔNG viết trùng thuật toán)
           [Tầng 1: Khối ML Pipeline tái sử dụng]
   config.py ──► train.py ──► q_table.npy ──► eval.py & inference.py
                    │                            │
               algorithm.py                  visualization.py
                    │
                 model.py
```

### 2.1. Vì sao tách rõ từng khâu ở Tầng 1 (ML Pipeline)?
1. **Không tạo file rỗng `dataset.py` hay `preprocessing.py`:**
   - Khác với Supervised ML (có file CSV/ảnh tĩnh) và khác với CartPole Lab 1 (phải chia bins liên tục bằng `discretizer.py`), **FrozenLake là Online Tabular RL**: môi trường `env.step(a)` sinh trải nghiệm `(s, a, r, s')` trực tiếp lúc huấn luyện, và state đã rời rạc sẵn `0..15`. Vì vậy `make_env()` trong `config.py` thay vai trò nguồn dữ liệu, không cố tạo file rỗng gây rối.
2. **Tách `model.py` (`QTable`) có `save()` / `load()` file `.npy`:**
   - Trong Tabular RL, bảng `Q (16, 4)` chính là **trọng số mô hình** (tương đương file `.pt` / `.ckpt` trong Deep Learning).
   - Lưu `q_table.npy` sau `train.py` giúp `eval.py` và `inference.py` chạy **độc lập hoàn toàn** (muốn chấm lại 1,000 ván hay bật `--render` xem agent đi thì nạp `.npy` trong 1 mili-giây, không phải train lại 20 giây!).
3. **Tách `algorithm.py` khỏi `train.py`:**
   - `algorithm.py` chỉ chứa công thức toán học thuần (`epsilon_greedy`, `q_learning`).
   - Khi làm **Phase 2 (SARSA)**, chỉ cần thêm đúng 1 hàm `sarsa()` vào `algorithm.py` — toàn bộ `config.py`, `model.py`, `eval.py`, `inference.py`, `visualization.py` đều tái sử dụng nguyên vẹn.
4. **Tách `eval.py` khỏi `inference.py`:**
   - `eval.py` đo **định lượng thống kê** trên hàng trăm ván (`500` ep, so Random vs Greedy, xuất biểu đồ).
   - `inference.py` chạy **quan sát định tính / thực chiến** trên 1 hoặc vài ván (in từng bước `s --(a)--> s'`, bật `--render` xem Pygame).
5. **Tách cấu hình ra `configs/*.yaml`:**
   - Mọi siêu tham số (`seed`, `is_slippery`, `episodes`, `alpha`, `gamma`, `eps_decay`, `output.dir`) nằm ngoài code. Muốn thử bản đồ `8x8` hay quét 3 mức `eps_decay` ở Phase 2, chỉ cần thêm file `.yaml` mới.

### 2.2. Vì sao thêm Tầng 2 (`phase1.py` + `main.py`)?
- Nếu chạy tay từng file Tầng 1, phải gõ 3 lệnh liên tiếp (`train.py` → `eval.py` → `inference.py`) và log in ra dài hàng chục dòng bảng Q.
- `phase1.py` gom đúng phạm vi **Bài 1** thành 1 hàm `run_phase1()` gọi lại `run_train`, `run_eval`, `run_inference` với chế độ **log tóm tắt gọn (~11 dòng)** để đọc nhanh kết quả; cần xem chi tiết mọi bảng chỉ việc thêm `--verbose`.
- `main.py` là công tắc chọn `--phase 1 | 2 | 3 | all`: sau này làm Phase 2 hay Phase 3 sẽ chỉ thêm file `phase2.py`, `phase3.py` mà **không đụng vào 1 dòng nào của Phase 1**.

### 2.3. Quy ước tài liệu trong code
- Mọi class/hàm dùng chuẩn docstring **reStructuredText (reST / Sphinx)** (`:param:`, `:type:`, `:return:`, `:rtype:`, `:ivar:`) để PyCharm tự nhận gợi ý kiểu và tham số.
- Mọi bước biến đổi dữ liệu quan trọng đều có chú thích `# -> ...` chỉ rõ `shape`, `dtype` và giá trị mẫu; khi cần soi chi tiết hơn thì tra chéo với [SCRIPT_DATA_FLOW.md](SCRIPT_DATA_FLOW.md).

---

## 3. Hướng dẫn sử dụng (`Usage Guide`)

Chạy từ thư mục gốc repo `Mario_Reinforcement_Learning`:

### Cách 1: Chạy nhanh theo Phase qua `main.py` *(khuyên dùng)*
```powershell
# Chạy Phase 1 mặc định (FrozenLake 4x4 băng trơn, log gọn + lưu model & 3 ảnh PNG)
python labs/lab2/scripts/main.py --phase 1

# Chạy Phase 1 bản không trơn (đối chiếu)
python labs/lab2/scripts/main.py --phase 1 --config labs/lab2/configs/frozenlake_4x4_det.yaml

# Bật log chi tiết (in đủ bảng tiến trình, Q-table 16x4, quỹ đạo từng bước)
python labs/lab2/scripts/main.py --phase 1 --verbose

# Chỉ kiểm tra số liệu, không vẽ ảnh PNG
python labs/lab2/scripts/main.py --phase 1 --no-plot
```

### Cách 2: Chạy lẻ từng khâu ML Pipeline *(khi debug hoặc thử nghiệm riêng)*
```powershell
# 1) Chỉ huấn luyện và lưu checkpoint q_table.npy + 2 biểu đồ train
python labs/lab2/scripts/train.py
python labs/lab2/scripts/train.py --config labs/lab2/configs/frozenlake_4x4_det.yaml

# 2) Chỉ đánh giá lại từ q_table.npy đã có (rất nhanh, không cần train lại)
python labs/lab2/scripts/eval.py
python labs/lab2/scripts/eval.py --random-only              # chỉ đo Random Baseline (seed=248)

# 3) Chỉ chạy suy luận thực chiến từ q_table.npy đã có
python labs/lab2/scripts/inference.py                       # 1 ván mẫu, in từng bước
python labs/lab2/scripts/inference.py --episodes 3 --render # mở cửa sổ Pygame xem 3 ván
```

### Cách 3: Thêm cấu hình thí nghiệm mới (không sửa code)
1. Sao chép [frozenlake_4x4_slippery.yaml](../configs/frozenlake_4x4_slippery.yaml) thành file mới trong `labs/lab2/configs/` (vd `frozenlake_8x8_slippery.yaml`).
2. Đổi `map_name`, `episodes`, `eps_decay` và `output.dir` sang thư mục riêng để không ghi đè kết quả cũ.
3. Chạy:
   ```powershell
   python labs/lab2/scripts/main.py --phase 1 --config labs/lab2/configs/frozenlake_8x8_slippery.yaml
   ```
