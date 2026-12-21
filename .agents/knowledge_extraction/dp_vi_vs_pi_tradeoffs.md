---
title: Model-Based DP Trade-offs — VI vs PI-iter vs PI-spsolve on High-Dimensional Sparse Grids
doc_type: Knowledge Extraction
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 1.0.0
status: verified
---

# Model-Based DP Trade-offs on 4D Sparse Empirical MDPs

## Context

Rút ra từ thực nghiệm Lab 1 Phase 3 (`labs/lab1/phase3_dp.py`) trên mô hình thực nghiệm CartPole-v1 (`NB = 10` → `S = 10,000`, `NB = 14` → `S = 38,416`, `γ = 0.99`, `500,000` uniform samples).

## Verified Findings

1. **SuperLU Fill-in makes direct `spsolve` prohibitively expensive on 4D grids despite few outer iterations:**
   - Although `PI-spsolve` converges in only `8` outer iterations (`NB = 10`) and `11` (`NB = 14`), sparse LU factorization on a 4D transition graph suffers severe fill-in:
     - `NB = 10`: `10.10s`, Peak RSS `227.3 MB (+101.6 MB)` — `11.2×` slower than `VI` (`0.905s`, `+0.2 MB`).
     - `NB = 14`: `120.20s`, Peak RSS `516.5 MB (+389.0 MB)` — `28.3×` slower than `VI` (`4.240s`, `+6.2 MB`).
   - **Rule of thumb:** Always measure native solver RAM via isolated subprocesses + OS Peak RSS (`psutil.Process().memory_info().peak_wset`), NOT `tracemalloc`, and prefer iterative SpMV methods (`VI`, `PI-iter`, or Modified PI) whenever $S \gtrsim 10^4$ in $d \ge 3$ dimensions.

2. **Banach Contraction Amplification requires `eps_eval <= (1 - γ) / γ * target_err` for iterative Policy Evaluation:**
   - Stopping `PI-iter` at $\max|\Delta V| < \varepsilon$ only bounds $\|V_k - V^\pi\|_\infty \le \frac{\gamma}{1-\gamma}\varepsilon$.
   - At $\gamma = 0.99$ and $\varepsilon = 10^{-6}$, actual `max|V_iter - V_direct|` was `6.62e-5` (violating `< 1e-5`). Tightening `eps_eval = 1e-7` provably caps the error below `9.9e-6` (`6.64e-6` on `NB = 10`, `1.96e-6` on `NB = 14`).

3. **Per-sweep cost difference explains why `PI-iter` rivals `VI` in wall-clock despite `4.8×`–`7.1×` more sweeps:**
   - Each inner sweep of `PI-iter` executes a single SpMV (`P_pi @ V`) with half the nonzeros and no `max_a`, costing `0.217 ms/sweep` (`NB = 10`) vs `0.934 ms/sweep` for `VI` (`4.3×` cheaper per sweep).

4. **Finite-sample aliasing induces closed communicating loops (`V ≈ 1/(1 - γ) = 100`) that erase cart-centering gradients:**
   - On `NB = 14` (`λ = 6.51`, visited `mean n(s,a) = 6.2`), `21.98%` (`8,444 / 38,416`) of states saturate at `V >= 99` because empirical interior loops have `0` sampled transitions to `TERM`.
   - On real `CartPole-v1`, both `NB = 10` (`329.2 ± 114.1`) and `NB = 14` (`325.3 ± 119.6`) achieve `0/100` pole falls, while `100%` of early terminations (`83/83` and `82/82`) are cart-position drifts (`|x| >= 2.4`) caused by uniform-box sampling noise + coarse `x` bins + flat `V ≈ 100` plateau.
