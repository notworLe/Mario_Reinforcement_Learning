---
title: Plan — Lab 1 Phase 3 Dynamic Programming (VI vs PI-iter vs PI-spsolve)
doc_type: Plan
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 1.0.0
status: approved
---

# Plan: `lab1_phase3_dp`

## Objective

Tham chiếu: `.agents/tasks/lab1_phase3_dp/task.md`.

Thực hiện đầy đủ **Lab 1 — Phase 3** từ Step 0 → Step 8 trên 2 model Phase 2 (`nb_10`, `nb_14`), không chỉnh sửa bất kỳ file/artifact nào của Phase 1 & Phase 2, xuất đủ artifacts + 4 biểu đồ PNG cho mỗi `NB` tại `labs/lab1/outputs/phase3/nb_{NB}/`, và viết báo cáo hoàn chỉnh tại `labs/lab1/docs/PHASE3.md`.

---

## Understanding & Key Technical Design

1. **Quy ước nạp Model Phase 2 (Read-only):**
   - Nạp `counts_a0.npz`, `counts_a1.npz`, `n_sa.npz`, `metrics.json` từ `labs/lab1/outputs/phase2/nb_{NB}/`.
   - Với `S = NB⁴`, `TERM = NB⁴` (tổng kích thước `S + 1`):
     - Cặp đã thăm (`n_sa[s, a] > 0`): `P_a[s, :] = counts_a[s, :] / n_sa[s, a]`, `R[s, a] = 1.0`.
     - Cặp chưa thăm (`n_sa[s, a] == 0`): bảo thủ gán `P_a[s, TERM] = 1.0`, `R[s, a] = 0.0` (ghi rõ số cặp và tỷ lệ `%` bị ảnh hưởng).
     - `TERM`: self-loop `P_a[TERM, TERM] = 1.0`, `R[TERM, a] = 0.0` → đảm bảo tổng **mọi hàng** của `P_0, P_1, P_π` bằng đúng `1.0`, ma trận `I - γ P_π` khả nghịch chặt (`γ = 0.99 < 1`) và nghiệm duy nhất có `V[TERM] = 0.0`.
2. **Gate Step 0 (Toy MDP 2 state):**
   - `S1` (idx 0), `S2` (idx 1), `TERM` (idx 2), `γ = 0.9`, `R = +1` cho `S1, S2`, `0` cho `TERM`.
   - Nghiệm giải tích: $V_1^* = 58 / 13.9 \approx 4.1727$, $V_2^* \approx 2.8777$, $\pi^* = (a_0, a_1)$.
   - Lưu lịch sử từng sweep của VI và từng vòng của PI để đưa trực tiếp vào ví dụ cho sinh viên trong `PHASE3.md`.
   - Bắt buộc unit test Step 0 PASS 100% trước khi chạy dữ liệu thật `nb_10` / `nb_14`.
3. **Value Iteration vs Policy Iteration (2 biến thể Evaluation):**
   - **VI:** `Q[a] = R[:, a] + γ * (P[a] @ V)`, `V = max_a Q`, dừng khi `max|ΔV| < ε` (`ε = 1e-6`), ghi `(sweep, delta, v_max, v_mean, elapsed_sec)`.
   - **PI-iter:** Khởi tạo `π = toàn a0`; mỗi vòng ngoài dựng `P_π = D_0 @ P_0 + D_1 @ P_1`, `R_π`, chạy Policy Evaluation lặp (warm-start từ `V` vòng trước) tới khi `max|ΔV| < eps_eval` (lưu ý toán học: với `γ = 0.99`, để đảm bảo tiêu chí `max|V_iter - V_direct| < 1e-5`, ta kiểm chứng trực tiếp ở Step 4; nếu `ε = 1e-6` khiến sai số tích lũy `γ/(1-γ)·ε` vượt `1e-5` thì chỉnh `eps_eval` chặt hơn hoặc ghi rõ trong báo cáo!). Policy Improvement giữ nguyên `π[s]` khi hòa Q (`|Q1 - Q0| <= 1e-12`) để chống dao động vô hạn.
   - **PI-spsolve:** Policy Evaluation giải trực tiếp `spsolve((I - γ P_π).tocsc(), R_π)`.
   - **Lưu artifacts PI:** lưu cả `V_pi_iter.npy` / `pi_pi_iter.npy`, `V_pi_spsolve.npy` / `pi_pi_spsolve.npy`, đồng thời lưu `V_pi.npy` / `pi_pi.npy` (từ `PI-spsolve` — nghiệm chính xác máy).
4. **Đo thời gian & Peak RSS công bằng (Step 5 — Q1 & Q2):**
   - Chạy **≥ 3 lần độc lập** trong **subprocess Python riêng** cho mỗi cặp `(NB, method)` qua `labs/lab1/phase3_dp.py --worker <method> --nb <NB>`.
   - Trong mỗi subprocess: đo wall-clock bằng `time.perf_counter()` và đo Peak RSS bằng `psutil.Process().memory_info().peak_wset` (tính cả bộ nhớ C/SuperLU bên trong `spsolve`), ghi cả `peak_rss_mb` tổng lẫn `delta_peak_rss_mb` (vượt baseline sau khi nạp model).
   - Đặt `timeout = 180s` cho mỗi worker (đặc biệt để ý `PI-spsolve` trên lưới 4D `nb_14` có `38,417` ẩn có thể tốn nhiều RAM/thời gian do LU fill-in — sẽ ghi nhận trung thực số đo thực tế!).
5. **Đánh giá trên môi trường thật (Step 6 — Mục 4.5):**
   - Chạy `π_vi` trên `gym.make("CartPole-v1")` thật (`100` episodes, `seed = 42 + ep`), **clip `obs` vào `CARTPOLE_DEFAULT_BOUNDS` trước khi digitize** bằng `src/rl/discretizer.py`.
   - Ghi nhận thêm `n_sa[s, a]` của từng bước đi thật để sẵn sàng vẽ thêm `visited_nsa_hist.png` nếu `π_DP` chơi kém.
   - So sánh với Random (`22.3 ± 11.9` từ `10,000` ep `seed = 42` của Phase 2) trên boxplot `eval_vs_random.png` và 3 tiêu chí đề bài.
6. **4 biểu đồ bắt buộc (tách riêng module `src/evaluation/dp_plots.py` giữ `visualization.py` gọn nhẹ):**
   1. `convergence.png` (Q1): `max|ΔV|` (log) theo **tổng sweep tích lũy** cho cả 3 đường `VI`, `PI-iter`, `PI-spsolve` *(ghi rõ PI-spsolve tiến theo số vòng giải hệ trực tiếp)*.
   2. `resources.png` (Q2): Bar chart 2 khung — Wall-clock time (`mean ± std`) & Peak RSS RAM (MB).
   3. `eval_vs_random.png` (Mục 4.5): Boxplot độ dài episode `π_DP` vs `Random`.
   4. `heatmap_V_pi.png`: Lát cắt `θ × θ̇` tại bin giữa của `(x, ẋ)` (`NB // 2`), reshape đúng thứ tự `(x, ẋ, θ, θ̇)` khớp `np.ravel_multi_index` của Phase 2, nền màu = `V(s)` kèm đường ranh giới quyết định của `π(s)`.

### Assumptions cần Kỹ sư xác nhận
1. Báo cáo lưu tại **`labs/lab1/docs/PHASE3.md`** (theo yêu cầu cuối tin nhắn: *"docs tên PHASE3.md nha không phải final"*).
2. Artifacts lưu tại **`labs/lab1/outputs/phase3/nb_{10,14}/`** (nhất quán với `labs/lab1/outputs/phase2/nb_{NB}/`).
3. Để tránh phình file `src/evaluation/visualization.py` (hiện đã ~790 dòng), mình tạo module mới **`src/evaluation/dp_plots.py`** (export qua `src/evaluation/__init__.py`) cho 4 biểu đồ Phase 3 theo đúng Single Responsibility trong `PROJECT_RULE.md`.
4. Với `PI-spsolve` trên `nb_14` (`38,417 × 38,417` 4D sparse), đặt giới hạn timeout an toàn `180s`/run để tránh treo máy nếu SuperLU fill-in quá lớn (nếu hoàn thành bình thường sẽ chạy đủ 3 lần và báo `mean ± std`; nếu vượt ngưỡng/OOM sẽ ghi trung thực vào báo cáo cho Q2!).

---

## Scope

- **In Scope:**
  - Tạo `src/rl/dp.py` + export tại `src/rl/__init__.py`.
  - Tạo `src/evaluation/dp_plots.py` + export tại `src/evaluation/__init__.py`.
  - Tạo `labs/lab1/phase3_dp.py` (orchestrator + worker subprocess).
  - Tạo `test/test_phase3_dp.py` (unit tests: tổng hàng `P = 1`, `TERM` self-loop, Toy MDP khớp `(4.17, 2.88)` cho VI/PI-iter/PI-spsolve, `max|V_iter - V_direct| < 1e-5`, và kiểm tra link + số liệu `PHASE3.md`).
  - Chạy Step 0 (Toy Gate) → Step 1–6 (`nb_10`) → Step 7 (`nb_14`) → kiểm tra trực quan toàn bộ 8 ảnh PNG (`4` ảnh × `2` NB).
  - Viết báo cáo `labs/lab1/docs/PHASE3.md` đầy đủ cấu trúc yêu cầu + 2 ví dụ sinh viên (Toy 2 state + State `5595` với số `Q(5595, 0)` & `Q(5595, 1)` tính thật) + Mục 5 (5 câu) + bảng tự kiểm tiêu chí hoàn thành.
  - Ghi `.agents/tests/lab1_phase3_dp.md`, `.agents/logs/lab1_phase3_dp.md`, `.agents/knowledge_extraction/`.
- **Out of Scope (TUYỆT ĐỐI KHÔNG CHẠM):**
  - Mọi file/artifact thuộc Phase 1 & Phase 2 (`labs/lab1/docs/{PHASE1,PHASE2,QUESTION}.md`, `labs/lab1/outputs/phase2/*`, `labs/lab1/{main,mountain_car,random_agent,mdp_cartpole,phase2_model_audit}.py`, `data/raw/*`).
  - `src/rl/discretizer.py`, `src/rl/model_audit.py`, `knowledge/mdp/*`, `pyproject.toml`.

---

## Work Breakdown

1. **Step 1 — Xây dựng DP Core (`src/rl/dp.py` + `src/rl/__init__.py`)**
   - `DPModel`, `build_toy_mdp()`, `load_phase2_dp_model()`, `value_iteration_dp()`, `policy_iteration_dp()` (`iterative` & `spsolve`), `cross_check_dp_results()`, `compute_state_q_values()`, `evaluate_dp_policy_real()`.
2. **Step 2 — Viết & Chạy Gate Step 0 Unit Tests (`test/test_phase3_dp.py`)**
   - Test `build_toy_mdp` khớp `(4.1727, 2.8777)` và `π* = (a0, a1)` cho cả VI, PI-iter, PI-spsolve; test tổng hàng `P = 1`, `TERM` self-loop `1.0`, `R[TERM]=0`, xử lý conservative cặp chưa thăm.
   - **Dừng kiểm tra:** chỉ sang Step 3 khi toàn bộ Step 0 unit tests PASS.
3. **Step 3 — Xây dựng 4 biểu đồ Phase 3 (`src/evaluation/dp_plots.py` + `src/evaluation/__init__.py`)**
   - `plot_dp_convergence`, `plot_dp_resources`, `plot_eval_vs_random`, `plot_value_policy_heatmap` (+ `plot_visited_nsa_histogram` dự phòng nếu cần).
4. **Step 4 — Tạo Script Orchestrator & Subprocess Worker (`labs/lab1/phase3_dp.py`)**
   - Chạy đầy đủ Step 1–6 cho `nb_10` và Step 7 cho `nb_14`: mỗi phương pháp đo ≥ 3 lần trong subprocess riêng bằng `psutil` (`peak_wset`), lưu đủ artifacts `V_vi.npy`, `pi_vi.npy`, `V_pi.npy`, `pi_pi.npy`, `convergence.csv`, `metrics.json`, `eval_vs_random.csv`, 4 PNG cho mỗi `NB`, và trích số `Q(5595, 0)` / `Q(5595, 1)` thật.
5. **Step 5 — Chạy thí nghiệm thật `nb_10` & `nb_14`, Kiểm tra chéo & Kiểm tra trực quan 8 ảnh PNG**
   - Xác minh mọi tiêu chí hoàn thành (`V.shape == (S+1,)`, `V.max() <= 100`, `max|V_iter - V_direct| < 1e-5`, kiểm tra chéo `VI` vs `PI`).
   - Mở xem trực quan toàn bộ ảnh PNG (chỉnh sửa nếu đè chữ/lệch trục).
   - Kiểm tra `git status` xác nhận **0 file Phase 1/2 bị sửa đổi**.
6. **Step 6 — Viết `labs/lab1/docs/PHASE3.md` & Chạy toàn bộ bộ Test Repo**
   - Viết đủ toàn bộ cấu trúc báo cáo (Mục tiêu → Input/Output/Artifact → Nạp model → VI → PI → So sánh Q1/Q2 → Đánh giá env thật → `NB=10` vs `NB=14` → 2 Ví dụ sinh viên Toy & `5595` → Mục 5 (5 câu) → Giới hạn → Bảng tự kiểm tiêu chí → Tái lập).
   - Bổ sung test kiểm tra link & khớp 100% số liệu `PHASE3.md` vào `test/test_phase3_dp.py`, chạy `python -m unittest discover -s test -p "test_*.py" -v`.
7. **Step 7 — Logging & Knowledge Extraction**
   - Ghi `.agents/tests/lab1_phase3_dp.md`, `.agents/logs/lab1_phase3_dp.md`, `.agents/knowledge_extraction/`.

---

## Risks & Mitigations

1. **Sai số tích lũy của `PI-iter` với `γ = 0.99` (`γ/(1-γ) · ε = 99 · 10⁻⁶ ≈ 10⁻⁴` có thể vượt ngưỡng kiểm tra `max|V_iter - V_direct| < 1e-5`):**
   - *Mitigation:* Trong `policy_iteration_dp`, đo trực tiếp `max|V_iter - V_direct|` ở Step 4; nếu dừng ở `max|ΔV| < 1e-6` khiến sai số vượt `1e-5`, ta kiểm chứng ngưỡng `eps_eval = 1e-7` (vẫn đáp ứng `< 1e-6` và đảm bảo chuẩn xác `< 1e-5` so với `spsolve`) và giải thích minh bạch hệ số khuếch đại $1/(1-\gamma)$ trong báo cáo!
2. **`spsolve` trên `nb_14` (`38,417` states 4D) bị LU fill-in lớn (tốn nhiều RAM/thời gian):**
   - *Mitigation:* Chạy trong subprocess riêng có `timeout = 180s` và `psutil` Peak RSS; luôn chạy `nb_10` xong xuôi trước khi chạy `nb_14`.
3. **Reshape nhầm thứ tự chiều khi vẽ `heatmap_V_pi.png`:**
   - *Mitigation:* Reshape tường minh `V[:nb**4].reshape(nb, nb, nb, nb)` theo đúng thứ tự `(x, x_dot, theta, theta_dot)` của `StateDiscretizer`, viết unit test đối chiếu 1-to-1 tọa độ lát cắt `(mid, mid, i_theta, i_omega)` với `discretizer.encode(...)`!

---

## Deliverables

- `src/rl/dp.py` + `src/rl/__init__.py`
- `src/evaluation/dp_plots.py` + `src/evaluation/__init__.py`
- `labs/lab1/phase3_dp.py`
- `labs/lab1/outputs/phase3/nb_{10,14}/{V_vi.npy, pi_vi.npy, V_pi.npy, pi_pi.npy, V_pi_iter.npy, pi_pi_iter.npy, V_pi_spsolve.npy, pi_pi_spsolve.npy, convergence.csv, metrics.json, eval_vs_random.csv, convergence.png, resources.png, eval_vs_random.png, heatmap_V_pi.png}`
- `labs/lab1/docs/PHASE3.md`
- `test/test_phase3_dp.py`
- `.agents/tests/lab1_phase3_dp.md`, `.agents/logs/lab1_phase3_dp.md`, `.agents/knowledge_extraction/`

---

## Approval Gate (Bắt buộc)

- **TRẠNG THÁI HIỆN TẠI: APPROVED** — Kỹ sư đã duyệt Plan Phase 3. Chuyển sang `EXECUTION.md`.
