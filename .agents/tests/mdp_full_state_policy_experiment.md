---
title: Test Report — Full-State Linear Policy Experiment & MDP Docs
doc_type: Test Report
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: passed
---

# Testing Report: `mdp_full_state_policy_experiment`

## Summary

Toàn bộ Smoke Test, Normal Test (`9/9` unit/integration tests), chạy thí nghiệm thực tế `temp/mdp_full_state_rollout.py`, kiểm tra trực quan PNG và kiểm chứng tự động `docs/mdp/README.md` đều **PASS**.

## Executed Tests

### 1. Smoke Test
- **Purpose:** Verify workspace import resolution và quy tắc biên (`>`, `== 0.0`, `< 0`) cùng shape/config guards của `LinearStatePolicy`.
- **Command:** `python test/test_mdp_rollout.py TestMDPRollout.test_imports_resolve_to_workspace_src TestMDPRollout.test_linear_state_policy_decision_rule_and_guards -v`
- **Result:** **PASS** (`2/2`, `0.003s`)

### 2. Normal Test — Full Test Suite & Real Rollout Experiment
- **Purpose:** Chạy toàn bộ `9/9` tests (cũ + mới), chạy thực tế `temp/mdp_full_state_rollout.py` (`20` episodes, `seed=42..61`), và kiểm tra trực quan `mdp_full_state_trajectories.png`.
- **Command:** `python -m unittest discover -s test -p "test_mdp_rollout.py" -v; if ($LASTEXITCODE -eq 0) { python temp/mdp_full_state_rollout.py }`
- **Result:** **PASS** (`9/9` tests trong `6.997s`, script exit code `0`)

### 3. Normal Test — Docs Link & Metric Integrity
- **Purpose:** Xác minh `docs/mdp/README.md` có toàn bộ link tương đối hợp lệ, `docs/pipelines/experiment.md` đã xóa sạch và mọi số liệu khớp 100% với 3 file `episode_summary.json` / `transitions.csv`.
- **Result:** **PASS** (`18/18` links exist, metrics verified 100%)

## Failed Tests

Không có.

## Evidence

- `LinearStatePolicy(0.05, 0.1, 1.0, 1.0)` trên `CartPole-v1` (`20` episodes, `seed=42..61`):
  - `steps min / mean / max = 500 / 500.00 / 500` (`std = 0.00`)
  - `terminated = 0/20`, `truncated = 20/20`, `total_transitions = 10,000`
  - `max|x| = 1.7352` (giảm từ `2.4045` của `AngleVelocityPolicy`, trong giới hạn `2.4`)
  - `max|θ| = 3.19°` (tăng nhẹ từ `2.80°`, xa ngưỡng `12.0°`)
- Biểu đồ `temp/outputs/mdp_full_state_rollout/mdp_full_state_trajectories.png`: xác minh trực quan sạch nhãn, `20/20` kết thúc bằng marker tím `D` (`truncated=True`) tại `t=500`.

## Recommendation

**Ready for Logging** (`LOGGING.md`).
