---
title: Execution Log — Lab 1 Phase 2 Model-Based MDP Audit (No DP/VI)
doc_type: Execution Log
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 1.0.0
status: done
---

# Execution Log: `lab1_phase2_model_audit`

## Task

- Task definition: `.agents/tasks/lab1_phase2_model_audit/task.md`
- Approved plan: `.agents/tasks/lab1_phase2_model_audit/plan.md` (`v0.3.0`)

## Objective

Thực hiện Lab 1 Phase 2 (Mục 4.1–4.3: dựng Model-Based MDP $(\hat{P}, \hat{R})$ từ samples, không chạy DP/VI), trả lời Q1 (Coverage theo $\lambda$ & `SE_worst`), Q2 (so phân phối Random Policy `10,000` ep trong $\hat{P}$ vs `100` ep Env thật), chốt `NB` cho Phase 3 và xuất báo cáo `labs/lab1/docs/PHASE2.md`.

## Summary

- Cập nhật `.gitignore` chặn `data/raw/*.npz` (xác minh `git check-ignore`).
- Xây dựng core tái sử dụng `src/rl/model_audit.py` (dataset raw + sanity checks + `meta.json`/`sha256` hỗ trợ `--sampling uniform|rollout`, `--seed`; ước lượng $\hat{P}(s'\mid s,a)$ & $\hat{R}(s,a)$; tính $\lambda$, $1-e^{-\lambda}$, `n_min`, `SE_worst`; mô phỏng vectorized `10,000` episodes trực tiếp trong CSR $\hat{P}$ không Bellman/không $V$; so sánh phân phối `W1`, `KS`).
- Bổ sung 2 hàm vẽ `plot_coverage_vs_lambda` và `plot_model_vs_real_distribution` vào `src/evaluation/visualization.py`.
- Tạo và chạy `labs/lab1/phase2_model_audit.py`: sinh raw `data/raw/cartpole_500k.npz` (`14.43 MB`, `terminated=7.72%`, gitignored), xuất artifacts nhẹ (`2.68 MB`) tại `labs/lab1/outputs/phase2/` và hoàn thiện báo cáo `labs/lab1/docs/PHASE2.md` (`v1.2.0`: bảng 7 cột, nâng so sánh Q2 lên ngang bằng `10,000` ep thật `22.3 ± 11.9` vs `10,000` ep model và đổi trục Y Q2 sang `Episodes (%)`).

## Modified Files

### Created
- `src/rl/model_audit.py`
- `labs/lab1/phase2_model_audit.py`
- `labs/lab1/docs/PHASE2.md`
- `labs/lab1/outputs/phase2/{summary.csv, coverage_grid.csv, q1_coverage_vs_lambda.png, q2_model_vs_real_dist.png, nb_*}`
- `data/raw/cartpole_500k.{npz,meta.json,sha256}` *(file `.npz` bị gitignore)*
- `test/test_model_audit.py`
- `.agents/tasks/lab1_phase2_model_audit/{task.md,plan.md}`
- `.agents/tests/lab1_phase2_model_audit.md`
- `.agents/logs/lab1_phase2_model_audit.md`
- `.agents/knowledge_extraction/model_rollout_validation_vs_real_env.md`

### Modified
- `.gitignore`
- `src/rl/__init__.py`
- `src/evaluation/__init__.py`
- `src/evaluation/visualization.py`

## Test Result

- Chi tiết tại `.agents/tests/lab1_phase2_model_audit.md`.
- **Smoke Test:** PASS (`4/4`, `1.428s`)
- **Normal Test:** PASS (`20/20` tests toàn repo trong `9.363s`, script thực tế `14s`, `git check-ignore` PASS, cả 2 PNG kiểm tra trực quan sạch, link & số liệu `PHASE2.md` khớp `summary.csv` 100%).

## Remaining Issues

- Phase 2 đã khép lại đúng phạm vi Mục 4.1–4.3 (chưa chạy DP). Sẵn sàng chuyển sang **Phase 3 (Mục 4.4–4.5 & Mục 5)**: chạy Value Iteration vs Policy Iteration trên các artifact `counts_a*.npz` đã lưu ở `NB = 10` và `NB = 14`, so sánh tốc độ hội tụ, tài nguyên và đánh giá policy thật trên `CartPole-v1`.
