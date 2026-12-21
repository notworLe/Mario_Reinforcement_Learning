---
title: Lab 1 Phase 3 — Dynamic Programming (Value Iteration vs Policy Iteration)
doc_type: Task
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 1.0.0
status: done
---

# Task: `lab1_phase3_dp`

## Task Metadata

- **Name:** `lab1_phase3_dp`
- **Status:** `Done`
- **Owner:** `notworLe`
- **Pipeline:** `MODEL_PIPELINE.md` *(Model-Based DP Planning, Benchmark & Real-Env Evaluation)*
- **Version:** `1.0.0`
- **Priority:** `High`

---

## Objective

Thực hiện **Lab 1 — Phase 3 (Mục 4.4, 4.5 & Mục 5)**: nạp nguyên trạng model $(\hat{P}, \hat{R})$ đã lưu ở Phase 2 (`nb_10` và `nb_14`, **TUYỆT ĐỐI không sửa Phase 1/2**), áp dụng **Value Iteration (VI)** và **Policy Iteration (PI)** với 2 biến thể Policy Evaluation (**PI-iter** lặp và **PI-spsolve** giải hệ tuyến tính trực tiếp), đo đạc khách quan để trả lời:
- **Q1:** Phương pháp nào hội tụ nhanh hơn? (so vòng ngoài, tổng sweep, wall-clock trung bình ± std qua ≥ 3 lần chạy)
- **Q2:** Phương pháp nào tốn tài nguyên hơn? (so Peak RSS trong subprocess riêng bằng `psutil` + chi phí mỗi vòng)
- **Mục 4.5:** Đánh giá $\pi_{\text{DP}}$ trên `CartPole-v1` thật (`≥ 100` episodes, `seed = 42`), so với Random Agent (`22.3 ± 11.9`) theo 3 tiêu chí (reward trung bình, tốc độ hội tụ, độ ổn định).
- **NB=10 vs NB=14 & Mục 5:** So sánh trade-off giữa 2 độ phân giải và trả lời 5 câu hỏi phân tích bản chất DP kèm số liệu thực đo.
- **Báo cáo đầu ra:** `labs/lab1/docs/PHASE3.md`.

---

## Inputs (Read-Only — KHÔNG được chỉnh sửa)

- Phase 2 artifacts:
  - `labs/lab1/outputs/phase2/nb_10/{counts_a0.npz, counts_a1.npz, n_sa.npz, metrics.json}`
  - `labs/lab1/outputs/phase2/nb_14/{counts_a0.npz, counts_a1.npz, n_sa.npz, metrics.json}`
- Discretizer tái sử dụng: `src/rl/discretizer.py` (`StateDiscretizer`, `CARTPOLE_DEFAULT_BOUNDS`).
- Baseline Random (Phase 2): `22.3 ± 11.9` (`10,000` ep, `seed = 42`).
- Tham số DP: $\gamma = 0.99$, $\varepsilon = 10^{-6}$, `seed = 42`, `NB ∈ {10, 14}`.

---

## Model Conventions & Verification Gate

- `P_a[s, :] = counts_a[s, :] / n_sa[s, a]` (CSR `float64`), `R[s, a] = 1.0` cho cặp đã thăm (`n_sa[s, a] > 0`).
- `TERM = NB⁴`: hấp thụ, **self-loop xác suất `1.0`** (`P_a[TERM, TERM] = 1.0`), `R[TERM, a] = 0.0`, `V[TERM] = 0.0`.
- Cặp chưa thăm (`n_sa[s, a] == 0`, có ở `nb_14`): bảo thủ — chuyển xác định sang `TERM` (`P_a[s, TERM] = 1.0`), `R[s, a] = 0.0`; ghi rõ cách xử lý và tỷ lệ `%` cặp bị ảnh hưởng vào báo cáo.
- **Gate Step 0 (Toy MDP 2 state):** `S1, S2 + TERM`, `R = +1`, `γ = 0.9` → kỳ vọng $V^* \approx (4.17, 2.88)$, $\pi^* = (a_0, a_1)$. Cả VI, PI-iter và PI-spsolve phải khớp chính xác trước khi chạy dữ liệu thật.

---

## Deliverables

1. **Core tái sử dụng (`src/`):**
   - `src/rl/dp.py`: `DPModel`, `build_toy_mdp()`, `load_phase2_dp_model()`, `value_iteration_dp()`, `policy_iteration_dp()` (`iterative` & `spsolve`), `cross_check_dp_results()`, `evaluate_dp_policy_real()` (có clip obs vào bounds và ghi nhận `n(s,a)` tại các state ghé qua).
   - `src/evaluation/dp_plots.py` *(hoặc bổ sung vào `src/evaluation/visualization.py`)*: đúng 4 hàm vẽ biểu đồ Phase 3 (`convergence.png`, `resources.png`, `eval_vs_random.png`, `heatmap_V_pi.png` + tùy chọn histogram `n(s,a)` nếu `π_DP` chơi kém).
   - Cập nhật exports tại `src/rl/__init__.py`, `src/evaluation/__init__.py`.
2. **Script thực thi & worker đo Peak RSS (`labs/lab1/`):**
   - `labs/lab1/phase3_dp.py` (chế độ orchestrator + `--worker {vi,pi_iter,pi_spsolve}` chạy subprocess riêng đo Peak RSS qua `psutil.Process().memory_info().peak_wset` lặp ≥ 3 lần).
3. **Artifacts (`labs/lab1/outputs/phase3/nb_{10,14}/`):**
   - `V_vi.npy`, `pi_vi.npy`, `V_pi_iter.npy`, `pi_pi_iter.npy`, `V_pi_spsolve.npy`, `pi_pi_spsolve.npy` *(cùng alias chuẩn `V_pi.npy`, `pi_pi.npy`)*
   - `convergence.csv`, `metrics.json`, `eval_vs_random.csv`
   - 4 ảnh PNG: `convergence.png`, `resources.png`, `eval_vs_random.png`, `heatmap_V_pi.png` *(+ `visited_nsa_hist.png` nếu cần giải thích khi `π_DP` chơi kém)*
4. **Báo cáo:** `labs/lab1/docs/PHASE3.md` (không sửa `PHASE1.md`, `PHASE2.md`).
5. **Unit Tests & Workflow:** `test/test_phase3_dp.py` + `.agents/tests/`, `.agents/logs/`, `.agents/knowledge_extraction/`.

---

## Constraints

- **TUYỆT ĐỐI KHÔNG SỬA** bất kỳ file/artifact nào của Phase 1 & Phase 2 (`PHASE1.md`, `PHASE2.md`, `outputs/phase2/*`, `data/raw/*`, `phase2_model_audit.py`, `random_agent.py`, `main.py`, `mountain_car.py`).
- **Không viết kết luận Q1/Q2 trước khi có số đo thực tế**; mọi con số và kết luận phải trích trực tiếp từ bảng đo.
- **Đo RAM bằng subprocess riêng + `psutil` Peak RSS** (không dùng `tracemalloc` cho `spsolve`).
- **Tên báo cáo:** `labs/lab1/docs/PHASE3.md` (không dùng `FINAL_REPORT.md`).

---

## Validation Checklist

- [x] Đã xác minh tồn tại đầy đủ Phase 2 inputs (`nb_10`, `nb_14`), `psutil` hỗ trợ `peak_wset` trên Windows, và giải giải tích Step 0 Toy MDP khớp $(4.1727, 2.8777)$
- [x] Kỹ sư duyệt `plan.md` trước khi triển khai
- [x] Hoàn tất toàn bộ Step 0–8, 10 ảnh PNG, báo cáo `labs/lab1/docs/PHASE3.md`, `24/24` tests PASS, và `0` file Phase 1/2 bị sửa đổi
