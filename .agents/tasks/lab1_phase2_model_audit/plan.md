---
title: Plan — Lab 1 Phase 2 Model-Based MDP, Coverage vs λ & Model Rollout Validation
doc_type: Plan
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.3.0
status: approved
---

# Plan: `lab1_phase2_model_audit` (v0.3.0 — Pure Model-Based RL)

## Objective

Tham chiếu: `.agents/tasks/lab1_phase2_model_audit/task.md`.

Thực hiện **Lab 1 — Phase 2** theo đúng khung Model-Based MDP từ samples (không chạy DP, không học policy, không chia A/B/Test kiểu Supervised):
1. Sinh và lưu 1 lần raw dataset liên tục `500,000` transitions `CartPole-v1` tại `data/raw/cartpole_500k.npz` (ignore git) kèm sanity check, `meta.json` và `sha256` qua CLI `--sampling uniform|rollout`, `--seed`.
2. Ước lượng $\hat{P}(s' \mid s, a) = \text{count}(s,a,s') / \text{count}(s,a)$ và $\hat{R}(s,a) = \text{mean}(r)$ cho `NB ∈ {4, 6, 8, 10, 14, 18}`, lưu artifact nhẹ mỗi `NB` + `summary.csv`.
3. **Q1 (Cần bao nhiêu sample?):** Quét `NB ∈ {4, 6, 8, 10, 14, 18}` × `N ∈ {10k, 50k, 100k, 250k, 500k}` (lấy $N$ dòng đầu từ file raw), vẽ **Coverage theo $\lambda = N / (2 \times NB^4)$ (trục x log)** cùng đường lý thuyết $1 - e^{-\lambda}$, và tính bảng `n_min`, `SE_worst = 0.5 / √n_min` tại `N = 500k`.
4. **Q2 (Model có chính xác không?):** So sánh **phân phối độ dài episode của Random Policy** (mean ± std + histogram) giữa **môi trường thật (`100` episodes, cùng seed `42` của Bài 3)** và **mô phỏng trực tiếp trong $\hat{P}$ (`10,000` episodes, không Bellman/không $V$)** cho từng `NB`.
5. Viết báo cáo ngắn gọn `labs/lab1/docs/PHASE2.md` trả lời trọn vẹn Mục 4.1–4.3 (Q1, Q2, chốt `NB` cho Phase 3, giới hạn phép thử random policy) + Phụ lục A (metrics) & B (thuật ngữ).

---

## Understanding

### 1. Ký hiệu & 3 điều kiện Model-Based (không DP)
- MDP: $(S, A, R, \gamma)$ với $S = \{0, \dots, NB^4 - 1\} \cup \{\text{TERM}\}$, $A = \{0, 1\}$, `bounds`: `x ±2.4, ẋ ±3, θ ±12°, θ̇ ±3`.
- Từ transitions `(s, a, r, s', terminated)` của môi trường → ước lượng:
  $$\hat{P}(s' \mid s, a) = \frac{\text{count}(s, a, s')}{\text{count}(s, a)}, \qquad \hat{R}(s, a) = \frac{1}{\text{count}(s, a)} \sum r$$
  *(Không đặt `r` vào ngoặc của $\hat{P}$; trên `CartPole-v1`, `r` luôn `+1` nên $\hat{R}(s, a) = 1.0$ cho mọi cặp đã thăm).*

### 2. Q1 — Quét `(NB, N)` theo $\lambda = N / (2 \times NB^4)$
- Lấy $N \in \{10\text{k}, 50\text{k}, 100\text{k}, 250\text{k}, 500\text{k}\}$ dòng đầu của cùng file `data/raw/cartpole_500k.npz` cho từng `NB ∈ {4, 6, 8, 10, 14, 18}` (`30` cặp).
- Tính $\lambda = N / (2 \times NB^4)$, `Coverage` thực đo (`% (s, a)` có `n >= 1`), `Coverage ≥ 10` (`% (s, a)` có `n >= 10`), đối chiếu đường lý thuyết $1 - e^{-\lambda}$.
- Tại `N = 500k`: tính thêm **`n_min`** (`min n(s,a)` trên toàn `2 × NB⁴` cặp), **`SE_mean = 0.5 / √λ`**, và **`SE_worst = 0.5 / √n_min`** (`N/A` nếu `n_min == 0` tức có cặp chưa từng thấy).
- **Biểu đồ Q1 (`q1_coverage_vs_lambda.png`):** Trục X là $\lambda$ (log scale), trục Y là Coverage (`%`), vẽ 6 đường của 6 `NB` cùng đường lý thuyết $1 - e^{-\lambda}$. Kỳ vọng 6 đường trùng khít lên đường lý thuyết (vừa trả lời Q1, vừa kiểm định code).
- Nêu rõ 2 lưu ý trong kết luận Q1:
  1. Với `500k`, `NB = 18` chỉ đạt $\lambda = 2.38$ (muốn $\lambda = 25$ cần `~5.25M` mẫu) → chỉ rõ `NB` nào đạt ngưỡng.
  2. $\lambda$ chỉ là trung bình; ở $\lambda = 25$ vẫn có ô chỉ khoảng `~8` mẫu → dùng `n_min` & `SE_worst` làm chuẩn an toàn.

### 3. Q2 — So sánh phân phối Random Policy: Env thật (`100` ep) vs Mô phỏng trong $\hat{P}$ (`10,000` ep)
- **Môi trường thật:** Chạy đúng `100` episodes Random Policy trên `gym.make("CartPole-v1")` với `seed = 42` (cùng cấu hình `seed + ep`, `env.action_space.seed(42)` của Bài 3 — khớp đúng 100 episode đầu của `PHASE1.md`).
- **Mô phỏng trong $\hat{P}$ (`N = 500k`):** Với mỗi `NB ∈ {4, 6, 8, 10, 14, 18}`:
  - Khởi tạo `10,000` trạng thái ban đầu đúng phân phối reset thật của `CartPole-v1` (`Uniform[-0.05, 0.05]^4`), digitize sang `s_0`.
  - Mỗi bước chọn `a ~ Uniform({0, 1})`, bốc `s' ~ P̂(· | s, a)` theo đúng phân phối tích lũy (CDF) của hàng `P[a][s, :]` trong CSR matrix (nhanh, chính xác, vector hóa theo episode hoặc bước, không gọi `env.step()`).
  - Dừng khi `s' == TERM` (hoặc gặp ô trống `n(s, a) == 0` → ghi riêng tỷ lệ `% unseen_stop`, hoặc đạt `max_steps = 500` tương ứng `truncated`).
- **Chỉ số so sánh:** `mean ± std`, `SE = std / √n`, `median`, khoảng cách phân phối `KS` / `Wasserstein-1` so với Env thật, và **Biểu đồ Q2 (`q2_model_vs_real_dist.png`)** hiển thị histogram chồng nhau (density) độ dài episode của **Model $\hat{P}$ (`10,000` ep)** vs **Env thật (`100` ep)** qua cả 6 mức `NB`.
- **Giới hạn bắt buộc ghi rõ:** Random policy chỉ quanh tâm và chết sớm (~22–25 bước) → phép thử này **chưa chứng minh $\hat{P}$ chính xác ở vùng trạng thái mà policy tốt sẽ đi qua** (việc kiểm chứng policy thuộc Phase 3 — DP).

### 4. Raw Dataset & Sanity Check
- Lưu 1 lần tại `data/raw/cartpole_500k.npz` (ignore `data/raw/*.npz` trong `.gitignore`), kèm `cartpole_500k.meta.json` và `cartpole_500k.sha256`.
- Sanity check trước khi lưu và sau khi đọc: `assert r == 1.0`, không có `NaN`/`Inf`, kiểm tra `s` trong `bounds`, log tỉ lệ `terminated`.
- `meta.json` ghi đủ: `gymnasium_version`, `numpy_version`, `scipy_version`, `sampling`, `bounds`, `seed`, `git_commit`, `n_samples`, `terminated_count`, `terminated_rate_pct`, `sha256`, `file_size_bytes`.
- CLI hỗ trợ `--sampling uniform|rollout`, `--seed`.

---

## Scope

- **In Scope:**
  - Cập nhật `.gitignore` (thêm `data/raw/*.npz`).
  - Tạo `src/rl/model_audit.py` + export tại `src/rl/__init__.py`.
  - Thêm `plot_coverage_vs_lambda` và `plot_model_vs_real_distribution` vào `src/evaluation/visualization.py` + export tại `src/evaluation/__init__.py`.
  - Tạo `labs/lab1/phase2_model_audit.py`.
  - Tạo `test/test_model_audit.py`.
  - Chạy Smoke Test → Normal Test → chạy thực tế `python labs/lab1/phase2_model_audit.py --sampling uniform --seed 42` → kiểm tra trực quan 2 biểu đồ PNG & `git check-ignore`.
  - Viết `labs/lab1/docs/PHASE2.md` (gọn, rõ, đủ Mục 4.1–4.3, Q1, Q2, chốt `NB`, giới hạn, Phụ lục A & B) + kiểm chứng tự động link & số liệu.
  - Ghi `.agents/tests/lab1_phase2_model_audit.md`, `.agents/logs/lab1_phase2_model_audit.md`, `.agents/knowledge_extraction/`.
- **Out of Scope:**
  - Không chạy DP / Value Iteration / Policy Iteration.
  - Không dùng split A/B/Test hay TV split-half / top-1 acc của plan cũ.
  - Không sửa `labs/lab1/mdp_cartpole.py`, `labs/lab1/docs/PHASE1.md`, `knowledge/mdp/*`, `src/rl/{types,policies,rollout,logger,discretizer,tabular_mdp}.py`.

---

## Work Breakdown

1. **Step 1 — Cập nhật `.gitignore` & Xây dựng `src/rl/model_audit.py`**
   - Thêm `data/raw/*.npz` vào `.gitignore`.
   - Cài đặt trong `src/rl/model_audit.py`:
     - `generate_and_save_raw_dataset(...)`, `validate_raw_dataset(...)`, `load_raw_dataset(...)` hỗ trợ `sampling ∈ {"uniform", "rollout"}`, `seed`, lưu `.npz` nén + `.meta.json` (đủ `gymnasium_version`, `sampling`, `bounds`, `seed`, `git_commit`, `terminated_rate_pct`, `sha256`) + `.sha256`.
     - `compute_coverage_stats(discretizer, s_ids, actions, rewards, s2_ids)`: dựng CSR `counts[a]`, `P[a]`, `R[a]`, `n[s, a]`, tính `λ`, `coverage_pct`, `coverage_theory_pct = 100*(1 - exp(-λ))`, `coverage_ge10_pct`, `n_min`, `se_mean = 0.5/√λ`, `se_worst = 0.5/√n_min` (`None` khi `n_min == 0`), `nnz`, `r_hat_min/mean/max`.
     - `evaluate_real_random_episodes(env_id="CartPole-v1", num_episodes=100, seed=42)`: thu phân phối độ dài episode trên env thật (đúng seed Bài 3).
     - `simulate_random_episodes_in_model(mdp, num_episodes=10_000, max_steps=500, seed=42)`: mô phỏng `10,000` episodes trực tiếp bằng sampling `s' ~ P̂(·|s,a)` từ CSR `P[a]`, khởi tạo từ phân phối reset thật `Uniform[-0.05, 0.05]^4`, dừng tại `TERM` / `unseen` / `max_steps`.
     - `compare_length_distributions(real_lengths, model_lengths)`: tính `mean`, `std`, `se`, `median`, `ks_stat`, `wasserstein_dist`.
     - `save_nb_artifacts(...)`: lưu `counts_a0.npz`, `counts_a1.npz`, `n_sa.npz`, `metrics.json`.
   - Export qua `src/rl/__init__.py`.
2. **Step 2 — Thêm 2 hàm vẽ vào `src/evaluation/visualization.py`**
   - `plot_coverage_vs_lambda(...)`: trục X $\lambda$ (log), trục Y Coverage (`%`), 6 đường `NB` + đường lý thuyết $1 - e^{-\lambda}$.
   - `plot_model_vs_real_distribution(...)`: lưới 2×3 histogram density so sánh độ dài episode **Model $\hat{P}$ (`10,000` ep)** vs **Env thật (`100` ep)** qua 6 `NB`, hiển thị `mean ± std` & đường trung bình.
   - Export qua `src/evaluation/__init__.py`.
3. **Step 3 — Tạo `labs/lab1/phase2_model_audit.py` & `test/test_model_audit.py`**
   - Script CLI (`--sampling uniform|rollout`, `--seed 42`, `--n-samples 500000`, `--bins 4 6 8 10 14 18`, `--n-grid 10000 50000 100000 250000 500000`, `--real-episodes 100`, `--model-episodes 10000`, `--output-dir`, `--raw-path`, `--force-regen`, `--show`).
   - Unit tests kiểm tra: sanity check (`r != 1.0`, `NaN`, bounds), cả 2 sampler `uniform` & `rollout`, `meta.json` + `sha256`, công thức `λ`, `1 - e^(-λ)`, `n_min`, `SE_worst`, mô phỏng trong $\hat{P}$ chính xác trên MDP đồ chơi giải tích (vd chuỗi xác suất rơi `TERM` = `p` → độ dài kỳ vọng `1/p`!), artifact `.npz`/`.json`, `git check-ignore`, và 2 hàm vẽ PNG.
4. **Step 4 — Chạy Testing 2 tầng (`TESTING.md`) & Thực nghiệm Phase 2**
   - **Smoke Test:** `python test/test_model_audit.py -v`.
   - **Normal Test:** Chạy `python labs/lab1/phase2_model_audit.py --sampling uniform --seed 42`, kiểm tra `git check-ignore data/raw/cartpole_500k.npz`, kiểm tra trực quan 2 biểu đồ PNG (`q1_coverage_vs_lambda.png`, `q2_model_vs_real_dist.png`), chạy toàn bộ bộ test repo (`test_*.py`).
5. **Step 5 — Viết báo cáo `labs/lab1/docs/PHASE2.md` & Kiểm chứng tự động**
   - Viết rõ ràng, súc tích:
     1. Mục tiêu (3 điều kiện Model-Based, không DP/VI) & Đặc tả MDP (Mục 4.1–4.2)
     2. Cấu hình thí nghiệm (bảng đầy đủ `NB`, `N=500k`, `uniform`, `bounds`, `NB⁴ + 1 TERM`, `seed`, `gymnasium version`, `git commit`)
     3. Raw dataset & Quy trình ước lượng ($\hat{P}(s'\mid s,a)$, $\hat{R}(s,a)$, `meta.json`, `sha256`, không commit raw)
     4. Artifact lưu (mỗi `NB` nhẹ + `summary.csv` + `coverage_grid.csv`)
     5. Bảng thống kê 6 `NB` tại `N = 500k` (`NB`, `S`, `λ`, `nnz`, `Coverage`, `Coverage≥10`, `n_min`, `SE_mean`, `SE_worst`, `Model mean±std` vs `Real mean±std`, `KS`/`Wasserstein`)
     6. Trả lời **Q1** (kèm biểu đồ `Coverage vs λ` & $1 - e^{-\lambda}$, 2 lưu ý về `NB=18` và `n_min`/`SE_worst`), **Q2** (kèm biểu đồ histogram 6 `NB` `10,000` ep Model vs `100` ep Real), và **chốt `NB` cho Phase 3 (DP)**
     7. Giới hạn (nhấn mạnh: random policy chỉ đi quanh tâm ~22–25 bước nên chưa kiểm chứng vùng của policy tốt — thuộc Phase 3; cùng 1 seed & uniform sampling)
     8. **Phụ lục A** (Lý thuyết metrics) & **Phụ lục B** (Thuật ngữ: `TERM`, `nnz`, `sweep`, `return`, `mẫu/(s,a)`).
   - Bổ sung test kiểm tra link & khớp 100% số liệu `PHASE2.md` vào `test/test_model_audit.py` và chạy lại toàn repo.
6. **Step 6 — Logging & Knowledge Extraction**
   - Ghi `.agents/tests/lab1_phase2_model_audit.md`, `.agents/logs/lab1_phase2_model_audit.md`, `.agents/knowledge_extraction/`.

---

## Risks & Mitigations

1. **Tốc độ mô phỏng `10,000` episodes × 6 `NB` trong $\hat{P}$:**
   - *Mitigation:* Precompute mảng `indptr`, `indices`, `cdf` từ CSR `P[a]` một lần cho mỗi `NB`, mô phỏng hàng loạt 10,000 episodes song song hoặc bằng vòng lặp NumPy gọn trên các episodes còn sống (`active_mask`) → 10,000 episodes × ~22 bước chỉ tốn ~0.1–0.3s mỗi `NB`!
2. **Trường hợp gặp ô trống `n(s, a) == 0` khi mô phỏng trong $\hat{P}$ (đặc biệt ở `NB = 18` với `λ = 2.38`):**
   - *Mitigation:* Dừng episode tại ô trống và đếm riêng `unseen_stop_pct` để thấy trực tiếp lỗi thiếu mẫu ảnh hưởng thế nào đến độ dài episode mô phỏng.

---

## Deliverables

- `src/rl/model_audit.py` + `src/rl/__init__.py`
- `src/evaluation/visualization.py` + `src/evaluation/__init__.py`
- `.gitignore`
- `data/raw/cartpole_500k.{npz,meta.json,sha256}` *(raw `.npz` bị gitignore)*
- `labs/lab1/phase2_model_audit.py`
- `labs/lab1/outputs/phase2/{summary.csv, coverage_grid.csv, q1_coverage_vs_lambda.png, q2_model_vs_real_dist.png, nb_*}`
- `labs/lab1/docs/PHASE2.md`
- `test/test_model_audit.py`
- `.agents/tests/lab1_phase2_model_audit.md`, `.agents/logs/lab1_phase2_model_audit.md`, `.agents/knowledge_extraction/`

---

## Approval Gate (Bắt buộc)

- **TRẠNG THÁI HIỆN TẠI: APPROVED** — Kỹ sư đã duyệt Plan v0.3.0. Chuyển sang `EXECUTION.md`.
