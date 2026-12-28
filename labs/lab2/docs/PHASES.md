# Lab 2 — Lộ Trình Các Phase (`PHASES.md`)

- **Motivation/Background**: Đề [REQUIREMENT.md](REQUIREMENT.md) chia Lab 2 thành 3 mảng rõ ràng (Bài 1 Q-learning, Bài 2 SARSA & so sánh, Phần C 5 câu phân tích). Chia nhỏ thành **3 Phase độc lập** giúp làm dứt điểm từng phần, khóa số liệu từng bước và chạy lại từng phần qua một điểm vào duy nhất [main.py](../scripts/main.py).
- **Purpose**: Định nghĩa rõ phạm vi, đầu vào/đầu ra, script phụ trách, trạng thái và lệnh chạy của từng Phase trong Lab 2.
- **References**: [REQUIREMENT.md](REQUIREMENT.md), [CODE_ARCHITECTURE.md](CODE_ARCHITECTURE.md), [SCRIPT_DATA_FLOW.md](SCRIPT_DATA_FLOW.md), [FINAL_REPORT.md](FINAL_REPORT.md), [main.py](../scripts/main.py).
- **Created**: 2026-12-27T20:10:00+07:00
- **Last Updated**: 2026-12-27T20:10:00+07:00

`[STATUS: ACTIVE]`

---

## Tổng quan 3 Phase

| Phase | Ánh xạ theo đề (`REQUIREMENT.md`) | Script điều phối | Trạng thái | Lệnh chạy nhanh |
|---|---|---|---|---|
| **Phase 1** | **Bài 1** — Q-learning trên `FrozenLake-v1` | [phase1.py](../scripts/phase1.py) | `[DONE]` | `python labs/lab2/scripts/main.py --phase 1` |
| **Phase 2** | **Bài 2** — SARSA & So sánh Q-learning vs SARSA | *(Sẽ tạo `phase2.py`)* | `[PENDING]` | `python labs/lab2/scripts/main.py --phase 2` |
| **Phase 3** | **Phần C** — Trả lời 5 câu phân tích & Báo cáo tổng hợp | *(Sẽ tạo `phase3.py`)* | `[PENDING]` | `python labs/lab2/scripts/main.py --phase 3` |

---

## Phase 1 — Bài 1: Q-learning trên FrozenLake `[DONE]`

### Mục tiêu
- Cài đặt Q-table, chính sách $\varepsilon$-greedy (có phá hòa ngẫu nhiên), và thuật toán **Q-learning (Off-policy TD Control)** trên `FrozenLake-v1` (4×4).
- Chứng minh 3 kết quả cần đạt của Bài 1:
  1. Agent học được đường đi tối ưu (cả bản không trơn và bản băng trơn).
  2. Q-table hội tụ (`max|ΔQ|` giảm dần theo episode).
  3. Tỉ lệ thắng tăng dần theo episode và vượt xa Random Baseline.

### Script & Config phụ trách
- **Điều phối:** [main.py](../scripts/main.py) → [phase1.py](../scripts/phase1.py)
- **Khối ML Pipeline dùng lại:** [config.py](../scripts/config.py), [model.py](../scripts/model.py), [algorithm.py](../scripts/algorithm.py), [train.py](../scripts/train.py), [eval.py](../scripts/eval.py), [inference.py](../scripts/inference.py), [visualization.py](../scripts/visualization.py)
- **Configs:** [frozenlake_4x4_slippery.yaml](../configs/frozenlake_4x4_slippery.yaml) *(mặc định)* và [frozenlake_4x4_det.yaml](../configs/frozenlake_4x4_det.yaml) *(đối chiếu không trơn)*

### Artifacts đầu ra & Số đo đã chốt
| Config | Model Checkpoint | Train Win (đầu → cuối) | Eval Greedy vs Random | Inference mẫu (`seed=100248`) | Biểu đồ PNG |
|---|---|---:|---:|---|---|
| `frozenlake_4x4_det.yaml` (`slippery=False`, 2k ep) | [q_table.npy](../outputs/frozenlake_4x4_det/q_table.npy) | 29.8% → 99.0% | **100.0%** vs 1.0% (`6.0` bước) | `GOAL` sau 6 bước | `learning_curve`, `q_policy_heatmap`, `eval_comparison` |
| `frozenlake_4x4_slippery.yaml` (`slippery=True`, 10k ep) | [q_table.npy](../outputs/frozenlake_4x4_slippery/q_table.npy) | 3.1% → 70.6% | **73.6%** vs 0.8% (`44.0/36.8` bước) | `GOAL` sau 14 bước | `learning_curve`, `q_policy_heatmap`, `eval_comparison` |

### Lệnh chạy Phase 1
```powershell
# Chạy Phase 1 mặc định (băng trơn, in log tóm tắt gọn)
python labs/lab2/scripts/main.py --phase 1

# Chạy Phase 1 bản không trơn (đối chiếu)
python labs/lab2/scripts/main.py --phase 1 --config labs/lab2/configs/frozenlake_4x4_det.yaml

# Xem thêm bảng chi tiết từng khâu / bỏ qua xuất PNG
python labs/lab2/scripts/main.py --phase 1 --verbose
python labs/lab2/scripts/main.py --phase 1 --no-plot
```

---

## Phase 2 — Bài 2: SARSA & So sánh Q-learning vs SARSA `[PENDING]`

### Phạm vi dự kiến (theo `REQUIREMENT.md` Bài 2)
- Thêm hàm `sarsa(...)` (On-policy TD Control) vào [algorithm.py](../scripts/algorithm.py) — giữ nguyên `model.py`, `config.py`, `eval.py`, `inference.py`.
- Tạo `phase2.py` và nối vào `run_phase2()` trong [main.py](../scripts/main.py):
  1. Huấn luyện SARSA trên cùng bộ cấu hình & seed với Q-learning (`is_slippery=True` và `False`).
  2. Vẽ **Learning Curve Q-learning vs SARSA trên cùng 1 biểu đồ**.
  3. Quét nhiều giá trị `eps_decay` (nhanh / vừa / chậm) và phân tích tác động.
  4. So sánh quỹ đạo & tỉ lệ rơi lỗ để chứng minh vì sao SARSA thường "an toàn" hơn Q-learning trong môi trường rủi ro.

---

## Phase 3 — Phần C: 5 Câu Phân Tích & Báo Cáo Tổng Hợp `[PENDING]`

### Phạm vi dự kiến (theo `REQUIREMENT.md` Phần C)
- Tổng hợp số liệu & biểu đồ từ Phase 1 và Phase 2 để trả lời đầy đủ 5 câu hỏi phân tích trong [FINAL_REPORT.md](FINAL_REPORT.md):
  1. Nguyên lý Q-learning & vì sao là *off-policy*.
  2. So sánh công thức cập nhật Q-learning vs SARSA và ảnh hưởng lên chiến lược học.
  3. Vai trò $\varepsilon$-greedy; hậu quả khi $\varepsilon$ quá lớn hoặc quá nhỏ.
  4. Môi trường rủi ro cao: Q-learning hay SARSA an toàn hơn? Vì sao?
  5. Đồ thị tổng reward dao động mạnh hoặc không tăng: 3 nguyên nhân & cách khắc phục.
- Nối hàm tổng hợp/kiểm tra artifact vào `run_phase3()` trong [main.py](../scripts/main.py) (nếu cần).
