---
title: Execution Log — Lab 1 Phase 3 Dynamic Programming (VI vs PI-iter vs PI-spsolve)
doc_type: Execution Log
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 1.0.0
status: done
---

# Execution Log: `lab1_phase3_dp`

## Task

- Task definition: `.agents/tasks/lab1_phase3_dp/task.md`
- Approved plan: `.agents/tasks/lab1_phase3_dp/plan.md` (`v1.0.0`)

## Objective

Thực hiện Lab 1 Phase 3 (Mục 4.4–4.5 & Mục 5): chạy Value Iteration, Policy Iteration lặp (`PI-iter`) và Policy Iteration giải hệ tuyến tính trực tiếp (`PI-spsolve`) trên mô hình Phase 2 (`NB ∈ {10, 14}`, read-only), đo tốc độ hội tụ (Q1) và Peak RSS / chi phí (Q2) trong subprocess riêng, đánh giá trên `CartPole-v1` thật so với Random Agent, và hoàn thiện báo cáo `labs/lab1/docs/PHASE3.md`.

## Summary

- Xây dựng DP core tái sử dụng `src/rl/dp.py` (export qua `src/rl/__init__.py`): `DPModel`, `build_toy_mdp`, `load_phase2_dp_model` (quy ước `TERM` self-loop & bảo thủ cặp chưa thăm `n=0`), `value_iteration_dp`, `policy_iteration_dp` (`iterative` & `spsolve`), `cross_check_dp_results`, `compute_state_q_breakdown`, `evaluate_dp_policy_real`.
- Xây dựng module trực quan hóa `src/evaluation/dp_plots.py` (export qua `src/evaluation/__init__.py`) với 4 biểu đồ bắt buộc (`convergence.png`, `resources.png`, `eval_vs_random.png`, `heatmap_V_pi.png`) và histogram chẩn đoán `visited_nsa_hist.png`.
- Xây dựng script `labs/lab1/phase3_dp.py` hỗ trợ cả `--worker` subprocess độc lập (đo `psutil` `peak_wset` bao gồm bộ nhớ native C/SuperLU), orchestrator đầy đủ Step 0 → Step 7, và `--replot-only`.
- Xác minh Step 0 Toy MDP PASS (`V* = (4.1727, 2.8777), π* = (0, 1)`), chạy đủ 3 subprocess runs/method trên `NB = 10` và `NB = 14` với `--eps-eval 1e-7` (đạt `max|V_iter - V_direct| < 1e-5` trên cả 2 NB), kiểm tra trực quan toàn bộ 10 ảnh PNG và hoàn thiện báo cáo `labs/lab1/docs/PHASE3.md`.

## Modified Files

### Created
- `src/rl/dp.py`
- `src/evaluation/dp_plots.py`
- `labs/lab1/phase3_dp.py`
- `labs/lab1/docs/PHASE3.md`
- `labs/lab1/outputs/phase3/{toy_mdp_summary.json, summary.json, nb_10/*, nb_14/*}`
- `test/test_phase3_dp.py`
- `.agents/tasks/lab1_phase3_dp/{task.md, plan.md}`
- `.agents/tests/lab1_phase3_dp.md`
- `.agents/logs/lab1_phase3_dp.md`
- `.agents/knowledge_extraction/dp_vi_vs_pi_tradeoffs.md`

### Modified
- `src/rl/__init__.py`
- `src/evaluation/__init__.py`

*(Xác nhận `0` file Phase 1 & Phase 2 bị sửa đổi.)*

## Test Result

- Chi tiết tại `.agents/tests/lab1_phase3_dp.md`.
- **Smoke Test (Step 0 Gate):** PASS (`2/2`, `0.062s`).
- **Normal Test (Full Phase 3 Run + 10 PNG Visual Audit + Repo Suite):** PASS (`24/24` tests toàn repo trong `10.384s`).

## Remaining Issues

- Không còn vấn đề chặn nghiệm thu. Nếu cần nâng `π_DP` từ `~329` lên sát `500/500` ở các lab sau, hướng tiếp theo là thu dữ liệu on-policy (hoặc iterative Dyna/model-free Q-learning/DQN) thay vì lấy mẫu đồng đều toàn hộp 4D.
