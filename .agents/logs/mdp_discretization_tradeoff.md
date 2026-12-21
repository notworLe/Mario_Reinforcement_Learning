---
title: Execution Log — Discretization & Data-vs-Compute Trade-off Experiment
doc_type: Execution Log
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: done
---

# Execution Log: `mdp_discretization_tradeoff`

## Task

- Task definition: `.agents/tasks/mdp_discretization_tradeoff/task.md`
- Approved plan: `.agents/tasks/mdp_discretization_tradeoff/plan.md`

## Objective

Xây dựng bộ core rời rạc hóa + Sparse Model-Based MDP + Value Iteration trong `src/`, chạy thí nghiệm so sánh **Fixed (`500k`)** vs **Proportional (`50 × NB⁴`)** trên `NB ∈ {4, 6, 8, 10, 14, 18}` cho `CartPole-v1`, xuất biểu đồ 2 khung và viết tài liệu đọc giải ngắn gọn tại `knowledge/mdp/docs/discretization_tradeoff.md`.

## Summary

- Đã tạo core tái sử dụng `src/rl/discretizer.py` (`StateDiscretizer`) và `src/rl/tabular_mdp.py` (`step_cartpole_batch`, `sample_and_build_cartpole_mdp`, `build_sparse_mdp`, `value_iteration`, `TabularPolicy`, `evaluate_policy`) sử dụng `scipy.sparse.csr_matrix` và kiểm chứng khớp vật lý `< 1e-6` với `gym.make("CartPole-v1")`.
- Đã bổ sung `plot_discretization_tradeoff` vào `src/evaluation/visualization.py` (vẽ `Mean Return vs NB` so sánh 2 đường và `VI Time / nnz vs NB` trục y log).
- Đã tạo và chạy `knowledge/mdp/mdp_discretization_tradeoff.py` (12 cấu hình, `100` episodes đánh giá thật mỗi cấu hình):
  - Fixed `500k`: `206.67 → 210.77 → 235.86 → 411.01 → 471.68 (peak NB=14) → 241.00 (collapse NB=18)`.
  - Proportional `50 × NB⁴`: `206.73 → 210.38 → 221.32 → 411.01 → 492.61 → 500.00 (100% tại NB=18)`.
- Đã viết báo cáo đọc giải ngắn gọn tại `knowledge/mdp/docs/discretization_tradeoff.md` và cập nhật liên kết trong `knowledge/mdp/README.md`.

## Modified Files

### Created
- `src/rl/discretizer.py`
- `src/rl/tabular_mdp.py`
- `knowledge/mdp/mdp_discretization_tradeoff.py`
- `knowledge/mdp/docs/discretization_tradeoff.md`
- `knowledge/mdp/outputs/mdp_discretization_tradeoff/tradeoff_results.csv`
- `knowledge/mdp/outputs/mdp_discretization_tradeoff/tradeoff_summary.json`
- `knowledge/mdp/outputs/mdp_discretization_tradeoff/discretization_tradeoff.png`
- `test/test_discretization_mdp.py`
- `.agents/tasks/mdp_discretization_tradeoff/task.md`
- `.agents/tasks/mdp_discretization_tradeoff/plan.md`
- `.agents/tests/mdp_discretization_tradeoff.md`
- `.agents/logs/mdp_discretization_tradeoff.md`
- `.agents/knowledge_extraction/discretization_data_bottleneck.md`

### Modified
- `src/rl/__init__.py`
- `src/evaluation/__init__.py`
- `src/evaluation/visualization.py`
- `knowledge/mdp/README.md`

## Deliverables

- Reusable tabular MDP core: `src/rl/discretizer.py`, `src/rl/tabular_mdp.py`
- Trade-off plotting utility: `src/evaluation/visualization.py` (`plot_discretization_tradeoff`)
- Benchmark script & outputs: `knowledge/mdp/mdp_discretization_tradeoff.py` & `knowledge/mdp/outputs/mdp_discretization_tradeoff/*`
- Concise explanation report: `knowledge/mdp/docs/discretization_tradeoff.md`
- Automated test suite: `test/test_discretization_mdp.py` (tổng repo `15/15 PASS`)

## Test Result

- Chi tiết tại `.agents/tests/mdp_discretization_tradeoff.md`.
- **Smoke Test:** PASS (`5/5`, `1.313s`, gồm physics parity `1,000/1,000` với `CartPole-v1` thật).
- **Normal Test:** PASS (`15/15`, `8.568s`) + benchmark đầy đủ exit code `0` (`40s`) + kiểm chứng trực quan PNG và đối chiếu 100% link/số liệu docs.

## Remaining Issues

- Lấy mẫu trong thí nghiệm này dùng Uniform box sampling (để kiểm soát chính xác mật độ `samples / (s, a)` toàn lưới); nếu mở rộng sang môi trường không thể reset tùy ý trạng thái (như game Mario), cần dùng Function Approximation (DQN/PPO) thay vì bảng rời rạc $O(NB^d)$.
