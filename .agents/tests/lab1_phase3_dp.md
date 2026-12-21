---
title: Test Report — Lab 1 Phase 3 Dynamic Programming (VI vs PI-iter vs PI-spsolve)
doc_type: Test Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 1.0.0
status: passed
---

# Testing Report: `lab1_phase3_dp`

## Summary

Toàn bộ kiểm thử 2 tầng (**Step 0 Gate / Smoke Test** → **Normal Test: chạy thực nghiệm `NB = 10` & `NB = 14`, kiểm tra trực quan 10 biểu đồ PNG, đối chiếu link/số liệu `PHASE3.md` và chạy toàn bộ test repo**) đều **PASS** (`24/24` tests toàn repo, `0` file Phase 1/2 bị chỉnh sửa).

## Executed Tests

1. **Smoke Test — Step 0 Gate & Model Invariants (`python test/test_phase3_dp.py -v`):**
   - Kiểm chứng Toy MDP 2 state (`S1, S2 + TERM`, `R = +1`, `γ = 0.9`) cho cả `VI`, `PI-iter`, `PI-spsolve` khớp nghiệm giải tích `(4.1727, 2.8777)` và `π* = (0, 1)`.
   - Kiểm chứng nạp read-only Phase 2 `nb_10` và `nb_14`: mọi hàng `P_0, P_1` có tổng bằng `1.0` (`atol = 1e-12`), `TERM` self-loop = `1.0`, `R[TERM] = 0.0`, cặp chưa thăm (`110` cặp ở `nb_14`) chuyển bảo thủ sang `TERM`, và thứ tự reshape 4D `(x, ẋ, θ, θ̇)` khớp 1-1 với `StateDiscretizer.decode`.
   - **Result:** **PASS** (`2/2`, `0.062s`).
2. **Diagnostic Discovery on `NB = 10` (`eps_eval = 1e-6` → `1e-7`):**
   - Chạy thử `NB = 10` với `eps_eval = 1e-6` ghi nhận `max|V_iter - V_direct| = 6.62e-5 > 1e-5` (đúng cận Banach $\frac{\gamma}{1-\gamma}\varepsilon = 99\times 10^{-6}$ với $\gamma = 0.99$).
   - **RCA & Fix:** Đặt `--eps-eval 1e-7` (bảo chứng lý thuyết $\|V_k - V^\pi\|_\infty < 9.9 \times 10^{-6} < 10^{-5}$) và giải thích minh bạch trong `PHASE3.md`.
3. **Normal Test — Full Phase 3 Experiment (`python labs/lab1/phase3_dp.py --bins 10 14 --runs 3 --eps-eval 1e-7 --worker-timeout 180`):**
   - Chạy đủ 3 isolated subprocess runs / method cho `vi`, `pi_iter`, `pi_spsolve` trên cả `NB = 10` và `NB = 14`, đo Peak RSS qua `psutil.Process().memory_info().peak_wset`.
   - Đánh giá `100` episodes `CartPole-v1` thật (`seed = 42`, clip vào bounds Phase 2) so với `10,000` episodes Random (`22.26 ± 11.92`).
   - **Result:** **PASS** (exit code `0`, `8m28s`, tất cả `7/7` `completion_checks` đều `true` ở cả `NB = 10` và `NB = 14`).
4. **Normal Test — Visual Inspection & Chart Polish:**
   - Mở xem trực quan cả `10` PNG (`4` biểu đồ chính + `1` histogram chẩn đoán `visited_nsa_hist.png` cho mỗi `NB`).
   - Tinh chỉnh 3 chi tiết: hạ hộp text `eval_vs_random.png` xuống dưới đường `y = 500`, bổ sung đường nét chấm `ε_eval = 1e-7` trên `convergence.png`, và dùng integer-centered bins cho `visited_nsa_hist.png`; chạy `--replot-only` và xác nhận lại toàn bộ ảnh sạch hoàn toàn.
5. **Normal Test — Full Repository Suite & `PHASE3.md` Verification (`python -m unittest discover -s test -p "test_*.py" -v`):**
   - Bao gồm `test_phase3_artifacts_and_completion_criteria` (kiểm tra đủ `15` artifact/NB, PNG header, `V.shape`, `V.max() <= 100`, `max|V_iter - V_direct| < 1e-5`, state `5595`) và `test_phase3_report_links_and_metric_consistency` (kiểm tra 100% link và số liệu trong `PHASE3.md`).
   - Kiểm tra `git status --short`: `0` file Phase 1/2 bị sửa đổi.
   - **Result:** **PASS** (`24/24`, `10.384s`).

## Failed Tests

Không có (lần chạy thử `eps_eval = 1e-6` đã được phân tích RCA và xử lý triệt để bằng `--eps-eval 1e-7`).

## Evidence

- `NB = 10`: `VI` `0.905 ± 0.051s` (`126.1 MB`), `PI-iter` `1.015 ± 0.036s` (`129.4 MB`), `PI-spsolve` `10.099 ± 0.365s` (`227.3 MB`); `max|V_iter - V_direct| = 6.64e-6 < 1e-5`; `same_pi = 100.0%`; real eval `329.23 ± 114.11` (`17.0%` at `500`, `0` pole falls, `83/83` cart drift `|x| >= 2.4`).
- `NB = 14`: `VI` `4.240 ± 0.442s` (`132.9 MB`), `PI-iter` `6.310 ± 0.066s` (`140.4 MB`), `PI-spsolve` `120.201 ± 11.126s` (`516.5 MB`); `max|V_iter - V_direct| = 1.96e-6 < 1e-5`; `same_pi = 99.969%` (`12` exact ties `max_q_gap = 2.22e-16`); `V_near_100 = 21.98%`; real eval `325.32 ± 119.64` (`18.0%` at `500`, `0` pole falls, `82/82` cart drift `|x| >= 2.4`).

## Recommendation

**Ready for Logging** (`LOGGING.md`) and **Knowledge Extraction** (`KNOWLEDGE_EXTRACTION.md`).
