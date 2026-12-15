---
title: Test Report — Lab 1 Phase 2 Model-Based MDP Audit (No DP/VI)
doc_type: Test Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 1.0.0
status: passed
---

# Testing Report: `lab1_phase2_model_audit`

## Summary

Toàn bộ kiểm thử 2 tầng (**Smoke Test** → **Normal Test**), chạy thực nghiệm `labs/lab1/phase2_model_audit.py`, xác minh `git check-ignore`, kiểm tra trực quan 2 biểu đồ PNG và đối chiếu tự động 100% link + số liệu trong `labs/lab1/docs/PHASE2.md` đều **PASS** (`20/20` tests toàn repo).

## Executed Tests

1. **Smoke Test (`python test/test_model_audit.py -v`):**
   - Kiểm tra cả 2 sampler `uniform` và `rollout`, sanity guards (`r != 1.0`, `NaN`, out-of-bounds), metadata đầy đủ & SHA-256 tamper detection.
   - Kiểm tra công thức $\lambda = N / (2 \times NB^4)$, $1 - e^{-\lambda}$, `n_min`, `SE_mean`, `SE_worst` (kể cả trả `None` khi `n_min = 0`), $\hat{R} = 1.0$.
   - Kiểm tra mô phỏng trong $\hat{P}$ khớp phân phối hình học giải tích (`Geometric(p=0.1)` trên `20,000` episodes: `E[L]=10.0`, `Std=9.487`) và xử lý đúng ô `unseen`.
   - Kiểm tra `git check-ignore data/raw/cartpole_500k.npz` (exit code `0`), lưu/đọc artifacts nhẹ và sinh PNG hợp lệ.
   - **Result:** **PASS** (`4/4`, `1.428s`).
2. **Normal Test — Real Experiment Execution (`python labs/lab1/phase2_model_audit.py --sampling uniform --seed 42`):**
   - Sinh `data/raw/cartpole_500k.npz` (`14.43 MB`, `terminated=38,599 / 7.72%`, `sha256=ba5e0a7e...`).
   - Quét đủ `30` điểm `(NB × N)` và chạy `10,000` episodes mô phỏng trong $\hat{P}$ cho 6 `NB` so với `100` episodes thật (`25.22 ± 14.12`, khớp chính xác `PHASE1.md`).
   - **Result:** **PASS** (exit code `0`, `14s`, toàn bộ artifacts nhẹ trong `labs/lab1/outputs/phase2/` = `2.68 MB`).
3. **Normal Test — Visual Inspection & Polish:**
   - Kiểm tra trực quan 2 biểu đồ PNG; tinh chỉnh `plot_coverage_vs_lambda` bỏ nét thẳng nối giữa các mốc nhảy 5× để 30 marker nằm rõ ràng trực tiếp trên đường lý thuyết $1 - e^{-\lambda}$ và dịch nhãn `λ=25` khỏi legend. Xác nhận lại cả 2 PNG sạch hoàn toàn.
4. **Normal Test — Full Repository Suite & `PHASE2.md` Integrity (`python -m unittest discover -s test -p "test_*.py" -v`):**
   - Bao gồm `test_phase2_report_links_and_metrics_match_outputs` xác minh toàn bộ link tương đối và 6 dòng số liệu `PHASE2.md` khớp `summary.csv` 100%.
   - **Result:** **PASS** (`20/20`, `9.363s`).

## Failed Tests

Không có.

## Evidence

- `git check-ignore -v data/raw/cartpole_500k.npz` → `.gitignore:226:data/raw/*.npz`
- Q1 collapse: `NB=14`: `99.86%` vs theory `99.85%`; `NB=18`: `90.75%` vs theory `90.76%`; `NB=10 (λ=25)`: `n_min=9`, `SE_worst=0.167`.
- Q2 distribution match vs Real (`25.22 ± 14.12`): `NB=4` (`13.53 ± 9.4`, `W1=11.70`) → `NB=10` (`17.48 ± 10.3`, `W1=7.74`) → `NB=14` (`19.14 ± 10.9`, `W1=6.09`, tốt nhất) → `NB=18` (`9.02 ± 6.8`, `unseen=81.80%`, sập).

## Recommendation

**Ready for Logging** (`LOGGING.md`).
