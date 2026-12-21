---
title: Test Report — Discretization & Data-vs-Compute Trade-off Experiment
doc_type: Test Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: passed
---

# Testing Report: `mdp_discretization_tradeoff`

## Summary

Cả Smoke Test (5 tests mới gồm physics parity với `gym.make("CartPole-v1")` trên `1,000` mẫu), Normal Test toàn repo (`15/15` tests), chạy benchmark đầy đủ 2 chế độ (`NB ∈ {4, 6, 8, 10, 14, 18}` × `{Fixed 500k, Proportional 50×NB⁴}`), kiểm tra trực quan biểu đồ PNG và kiểm chứng link/số liệu docs đều **PASS**.

## Executed Tests

1. **Smoke Test (`test/test_discretization_mdp.py`):**
   - `StateDiscretizer` khớp đúng ví dụ `x=0.4 -> bin 5`, `(2,5,2,1) -> 2521`, mixed-radix và `encode_batch == encode`.
   - `step_cartpole_batch` khớp động lực học thật `gym.make("CartPole-v1")` trên `1,000` mẫu (`max_abs_diff < 1e-6`, `terminated` và `reward` khớp 1000/1000).
   - `SparseMDP` hàng đã thăm tổng = `1.0` (`atol=1e-12`), hàng chưa thăm & `TERM` = `0.0`, `nnz == sum(P[a].nnz)`.
   - `value_iteration` hội tụ, `TabularPolicy` đánh giá tốt trên `CartPole-v1` thật, `plot_discretization_tradeoff` tạo PNG hợp lệ.
   - **Result:** **PASS** (`5/5`, `1.313s`).
2. **Normal Test — Full Benchmark (`python knowledge/mdp/mdp_discretization_tradeoff.py`):**
   - Chạy đủ 12 cấu hình (`6` Fixed + `6` Proportional, tổng cộng tới `5.25M` samples ở `NB=18`), mỗi cấu hình đánh giá `100` episodes trên `gym.make("CartPole-v1")` thật (`seed=10000..10099`).
   - **Result:** **PASS** (exit code `0`, `40s`).
3. **Normal Test — Visual Inspection & Polish:**
   - Kiểm tra ảnh PNG lần 1 phát hiện nhãn `236`/`221` tại `NB=8` bị đè và nhãn trục `104k` thay vì làm tròn `105k` → đã sửa trong `src/evaluation/visualization.py`, re-render từ `tradeoff_summary.json` và xác nhận trực quan lần 2 sạch hoàn toàn.
4. **Normal Test — Full Suite & Docs Verification (`python -m unittest discover -s test -p "test_*.py" -v`):**
   - Bao gồm kiểm tra toàn bộ link tương đối trong `knowledge/mdp/README.md` và `knowledge/mdp/docs/discretization_tradeoff.md`, đồng thời đối chiếu tự động toàn bộ 12 dòng số liệu với `tradeoff_summary.json`.
   - **Result:** **PASS** (`15/15`, `8.568s`).

## Failed Tests

Không có (lỗi nhãn đè trên đồ thị ở lần kiểm tra trực quan 1 đã được sửa và re-verify).

## Evidence

- Fixed `500k`: `NB=14` đạt đỉnh `471.68 ± 73.4` (`83.0%` đạt 500, `cov=99.85%`, `t_vi=1.166s`), `NB=18` sập còn `241.00 ± 140.0` (`7.0%`, `cov=90.73%`, `t_vi=3.203s`).
- Proportional `50 × NB⁴`: `NB=14` đạt `492.61 ± 33.5` (`92.0%`, `cov=100.00%`, `t_vi=1.149s`), `NB=18` đạt `500.00 ± 0.0` (`100.0%`, `cov=100.00%`, `t_vi=4.772s`).
- Artifacts: `knowledge/mdp/outputs/mdp_discretization_tradeoff/{tradeoff_results.csv, tradeoff_summary.json, discretization_tradeoff.png}` và `knowledge/mdp/docs/discretization_tradeoff.md`.

## Recommendation

**Ready for Logging** (`LOGGING.md`).
