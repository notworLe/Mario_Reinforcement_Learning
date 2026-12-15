---
title: Lab 1 Phase 2 — Model-Based MDP Estimation, Coverage vs λ, and Model Rollout Validation
doc_type: Task
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.3.0
status: approved
---

# Task: `lab1_phase2_model_audit`

## Task Metadata

- **Name:** `lab1_phase2_model_audit`
- **Status:** `Done`
- **Owner:** `notworLe`
- **Pipeline:** `MODEL_PIPELINE.md` *(Model-Based MDP Estimation & Rollout Validation — No DP/VI)*
- **Version:** `0.3.0`
- **Priority:** `High`

---

## Objective

Thực hiện **Lab 1 — Phase 2 (Mục 4.1 – 4.3: Dựng Model-Based MDP $(\hat{P}, \hat{R})$ từ Samples, KHÔNG học policy, KHÔNG chạy DP/VI)** và xuất báo cáo nghiệm thu tại `labs/lab1/docs/PHASE2.md`:
1. Sinh và lưu 1 lần bộ raw dataset liên tục `500,000` transitions `(s, a, r, s', terminated)` tại `data/raw/cartpole_500k.npz` (nén ~15–20 MB, ignore git, kèm `meta.json` & `sha256`, sanity check đầy đủ, CLI `--sampling uniform|rollout`, `--seed`).
2. Ước lượng $\hat{P}(s' \mid s, a) = \text{count}(s, a, s') / \text{count}(s, a)$ và $\hat{R}(s, a) = \text{trung bình } r$ trên `NB ∈ {4, 6, 8, 10, 14, 18}`, lưu artifact nhẹ (`counts_a0.npz`, `counts_a1.npz`, `n_sa.npz`, `metrics.json`) và `summary.csv`.
3. **Trả lời Q1 (Cần bao nhiêu sample?):** Quét lưới 2 chiều `NB ∈ {4, 6, 8, 10, 14, 18}` × `N ∈ {10k, 50k, 100k, 250k, 500k}` (lấy $N$ dòng đầu từ file raw, không sinh lại), vẽ biểu đồ **Coverage theo $\lambda = N / (2 \times NB^4)$ (trục x log)** cùng đường lý thuyết $1 - e^{-\lambda}$, và tính cột **`n_min` & `SE_worst = 0.5 / √n_min`** tại `N = 500k`.
4. **Trả lời Q2 (Model có chính xác không?):** So sánh **phân phối độ dài episode của Random Policy** (mean ± std + histogram) giữa **môi trường `CartPole-v1` thật (`100` episodes, cùng seed Bài 3)** và **mô phỏng trực tiếp trong $\hat{P}$ (`10,000` episodes, khởi tạo từ state thật đã digitize, bốc $s' \sim \hat{P}(\cdot \mid s, a)$ tới khi vào `TERM`, không Bellman/không $V$)**.
5. Chốt `NB` cho Phase 3 (DP), ghi rõ giới hạn phép thử random policy và đầy đủ Phụ lục A (Lý thuyết metrics) & B (Thuật ngữ).

---

## Inputs & Configuration

- **MDP:** `CartPole-v1`, $S = \{0, \dots, NB^4 - 1\} \cup \{\text{TERM}\}$ (`TERM = NB⁴` hấp thụ), $A = \{0, 1\}$, `bounds`: `x ±2.4`, `ẋ ±3`, `θ ±12°`, `θ̇ ±3`, $\gamma = 0.99$ (khai báo trong đặc tả MDP, chưa chạy DP ở Phase 2).
- **Lưới thí nghiệm Q1:** `NB ∈ {4, 6, 8, 10, 14, 18}` × `N ∈ {10k, 50k, 100k, 250k, 500k}` (`30` điểm đo).
- **Lấy mẫu raw dataset:** CLI `--sampling uniform|rollout` (chạy Phase 2 mặc định `uniform` để đối chiếu đúng đường lý thuyết $1 - e^{-\lambda}$), `--seed 42`, `N = 500,000`.
- **Đánh giá Q2 (Random Policy Distribution Match):**
  - Môi trường thật (`CartPole-v1`): `100` episodes với `seed = 42` (`seed + ep` cho `ep = 0..99`, khớp đúng 100 episode đầu của Bài 3 trong `PHASE1.md`).
  - Mô phỏng trong $\hat{P}$ (`N = 500k`): `10,000` episodes cho mỗi `NB ∈ {4, 6, 8, 10, 14, 18}`, `seed = 42`, trạng thái khởi tạo lấy đúng phân phối `CartPoleEnv.reset()` (`Uniform[-0.05, 0.05]^4`) rồi digitize.

---

## Deliverables

1. **Core tái sử dụng (`src/`):**
   - `src/rl/model_audit.py`: quản lý raw dataset + sanity check + `meta.json`/`sha256` (`--sampling uniform|rollout`, `--seed`), quét `(NB, N)` tính `λ`, `Coverage`, `Coverage≥10`, `n_min`, `SE_mean`, `SE_worst`, `nnz`, `R̂`, mô phỏng Random Policy `10,000` episodes trong $\hat{P}$ + chạy `100` episodes thật, lưu artifact nhẹ từng `NB`.
   - `src/evaluation/visualization.py`: thêm `plot_coverage_vs_lambda` (Q1) và `plot_model_vs_real_distribution` (Q2).
   - Cập nhật exports ở `src/rl/__init__.py` và `src/evaluation/__init__.py`.
2. **Git ignore:** Cập nhật `.gitignore` chặn `data/raw/*.npz`.
3. **Raw dataset chung nhóm (`data/raw/`):** `cartpole_500k.npz` (ignore git), `cartpole_500k.meta.json`, `cartpole_500k.sha256`.
4. **Script & Artifacts Phase 2 (`labs/lab1/`):**
   - `labs/lab1/phase2_model_audit.py`
   - `labs/lab1/outputs/phase2/nb_{4,6,8,10,14,18}/{counts_a0.npz, counts_a1.npz, n_sa.npz, metrics.json}`
   - `labs/lab1/outputs/phase2/summary.csv` (6 dòng tại `N = 500k`)
   - `labs/lab1/outputs/phase2/coverage_grid.csv` (30 dòng `NB × N`)
   - `labs/lab1/outputs/phase2/q1_coverage_vs_lambda.png`
   - `labs/lab1/outputs/phase2/q2_model_vs_real_dist.png`
5. **Báo cáo Phase 2:** `labs/lab1/docs/PHASE2.md`.
6. **Tests & Workflow:** `test/test_model_audit.py` + `.agents/tests/`, `.agents/logs/`, `.agents/knowledge_extraction/`.

---

## Constraints

- **Tuyệt đối không dùng DP / Bellman / $V(s)$ / học policy** trong Phase 2.
- **Không chia A/B/Test kiểu Supervised Learning** — bỏ hẳn `TV split-half`, `top-1 acc`, `mean max-prob` của bản plan cũ; tập trung đúng 2 thí nghiệm RL-native: **(Q1) Coverage vs $\lambda$ & `SE_worst(n_min)`** và **(Q2) Phân phối Random Rollout `10,000` ep trong $\hat{P}$ vs `100` ep Env thật**.
- **Không commit `data/raw/*.npz` vào git** (xác minh bằng `git check-ignore`).
- **No fabricated numbers:** Mọi con số lấy 100% từ lần chạy thực tế.

---

## Validation Checklist

- [x] Bám sát đúng thiết kế mới (3 điều kiện Model-Based, ký hiệu $\hat{P}(s'\mid s,a)$ & $\hat{R}(s,a)$, Q1 quét `NB × N` theo $\lambda$ & $1-e^{-\lambda}$ + `SE_worst(n_min)`, Q2 so phân phối `100` ep thật vs `10,000` ep trong $\hat{P}$)
- [x] Giữ đầy đủ sanity checks dataset, `meta.json` (version, sampling, bounds, seed, commit hash, sha256, `% terminated`), CLI `--sampling uniform|rollout`, `--seed`, và Phụ lục A & B
- [x] Kỹ sư duyệt `plan.md` v0.3.0
