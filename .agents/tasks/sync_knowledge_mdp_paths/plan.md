---
title: Plan — Sync Paths & References for knowledge/mdp/
doc_type: Plan
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Plan: `sync_knowledge_mdp_paths`

## Objective

Tham chiếu: `.agents/tasks/sync_knowledge_mdp_paths/task.md`.

Cập nhật đồng bộ đường dẫn `REPO_ROOT`, `DEFAULT_OUTPUT_DIR`, liên kết Markdown, lệnh CLI và test sau khi Kỹ sư chuyển cụm thực nghiệm MDP sang `knowledge/mdp/`.

---

## Understanding

Kết quả quét thực tế các lỗi lệch đường dẫn hiện có:
1. **`knowledge/mdp/mdp_action0_rollout.py`, `mdp_angle_velocity_rollout.py`, `mdp_full_state_rollout.py`:**
   - Đang đặt `REPO_ROOT = Path(__file__).resolve().parents[1]` → trỏ nhầm vào `knowledge/` thay vì root repo.
   - Đang đặt `DEFAULT_OUTPUT_DIR = REPO_ROOT / "temp" / "outputs" / ...` → trỏ về thư mục `temp/` cũ thay vì `knowledge/mdp/outputs/...`.
2. **`knowledge/mdp/README.md`:**
   - 3 link script và 3 lệnh CLI vẫn ghi `temp/mdp_*_rollout.py` (`../../temp/...`).
   - 9 link artifacts vẫn ghi `../../temp/outputs/...` thay vì `outputs/...`.
   - 5 link `../../src/...` hiện vẫn đúng (cùng độ sâu 2 cấp).
3. **`.agents/knowledge_extraction/`:**
   - `angle_velocity_policy_analysis.md` và `mdp_rollout_and_env_conventions.md` còn nhắc đường dẫn artifact cũ `temp/outputs/...`.

### Giải pháp đề xuất
- Trong cả 3 script `knowledge/mdp/mdp_*_rollout.py`:
  - Xác định `REPO_ROOT` bền vững theo file mốc `pyproject.toml`: `next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())` (không bị gãy lại nếu di chuyển thư mục ở độ sâu khác).
  - Đặt `DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs" / "<run_name>"` để luôn lưu output ngay cạnh script trong `knowledge/mdp/outputs/`.
- Cập nhật `knowledge/mdp/README.md` dùng link tương đối cục bộ (`mdp_*_rollout.py`, `outputs/...`) và lệnh CLI `python knowledge/mdp/mdp_*_rollout.py`.
- Cập nhật đường dẫn artifact trong `.agents/knowledge_extraction/*.md` (giữ nguyên `.agents/logs/` và `.agents/tests/` cũ để bảo toàn lịch sử).

---

## Scope

- **In Scope:**
  - Sửa `knowledge/mdp/mdp_action0_rollout.py`
  - Sửa `knowledge/mdp/mdp_angle_velocity_rollout.py`
  - Sửa `knowledge/mdp/mdp_full_state_rollout.py`
  - Sửa `knowledge/mdp/README.md`
  - Cập nhật `test/test_mdp_rollout.py` (thêm test xác minh `REPO_ROOT` và `DEFAULT_OUTPUT_DIR` của 3 script trong `knowledge/mdp/`)
  - Cập nhật tham chiếu đường dẫn trong `.agents/knowledge_extraction/{angle_velocity_policy_analysis,mdp_rollout_and_env_conventions}.md`
  - Chạy Smoke Test → Normal Test (chạy cả 3 script từ repo root và chạy thử 1 script từ `knowledge/mdp/`, xác nhận `temp/outputs/` không bị tái tạo, kiểm tra 100% link trong `knowledge/mdp/README.md`)
  - Ghi báo cáo test & execution log tại `.agents/tests/` và `.agents/logs/`
- **Out of Scope:**
  - Không sửa `src/rl/*`, `src/evaluation/*`, `temp/temp1.py`, `docs/*`, `labs/*`, `pyproject.toml`.
  - Không sửa lịch sử cũ trong `.agents/logs/`, `.agents/tests/`, `.agents/tasks/`.

---

## Work Breakdown

1. **Step 1 — Đồng bộ `REPO_ROOT` & `DEFAULT_OUTPUT_DIR` cho 3 script trong `knowledge/mdp/`**
   - Cập nhật `mdp_action0_rollout.py`, `mdp_angle_velocity_rollout.py`, `mdp_full_state_rollout.py`.
2. **Step 2 — Đồng bộ liên kết & lệnh CLI trong `knowledge/mdp/README.md` và `.agents/knowledge_extraction/`**
   - Sửa toàn bộ đường dẫn script & artifacts sang `knowledge/mdp/` và `outputs/...`.
3. **Step 3 — Bổ sung test kiểm tra đường dẫn & Chạy Testing 2 tầng (`TESTING.md`)**
   - **Smoke Test:** Verify import & `DEFAULT_OUTPUT_DIR` của cả 3 script trỏ đúng `knowledge/mdp/outputs/...`.
   - **Normal Test:** Chạy `python -m unittest discover -s test -p "test_mdp_rollout.py" -v`, chạy thực tế cả 3 script `knowledge/mdp/mdp_*_rollout.py` (kể cả chạy từ CWD `knowledge/mdp/`), xác nhận `temp/outputs` không xuất hiện, và kiểm chứng 100% link + số liệu trong `knowledge/mdp/README.md`.
4. **Step 4 — Logging**
   - Ghi `.agents/tests/sync_knowledge_mdp_paths.md` và `.agents/logs/sync_knowledge_mdp_paths.md`.

---

## Risks

- Nếu `temp/outputs/` vô tình còn được trỏ ở đâu đó, chạy script sẽ tạo lại thư mục rác trong `temp/`.
  - *Mitigation:* Assert trực tiếp `not (REPO_ROOT / "temp" / "outputs").exists()` sau khi chạy đủ 3 script trong Normal Test.

---

## Validation

- `python -m unittest discover -s test -p "test_mdp_rollout.py" -v` → PASS.
- Chạy cả 3 script `python knowledge/mdp/mdp_*_rollout.py` → exit code `0`, output ghi đúng vào `knowledge/mdp/outputs/...`, không tạo `temp/outputs/`.
- Kiểm tra tự động 100% link tương đối trong `knowledge/mdp/README.md` đều tồn tại.

---

## Deliverables

- 3 script đã đồng bộ trong `knowledge/mdp/`
- `knowledge/mdp/README.md` đã đồng bộ
- `test/test_mdp_rollout.py` (thêm test bảo vệ đường dẫn)
- `.agents/knowledge_extraction/*.md` (cập nhật tham chiếu)
- `.agents/tests/sync_knowledge_mdp_paths.md`, `.agents/logs/sync_knowledge_mdp_paths.md`

---

## Estimated Impact

- **Chỉnh sửa:** `knowledge/mdp/{mdp_action0_rollout.py, mdp_angle_velocity_rollout.py, mdp_full_state_rollout.py, README.md}`, `test/test_mdp_rollout.py`, `.agents/knowledge_extraction/*.md`.
- **Không đụng tới:** `src/*`, `temp/temp1.py`, `docs/*`, `labs/*`, `pyproject.toml`, các file lịch sử cũ trong `.agents/logs/` & `.agents/tests/`.

---

## Approval Gate (Bắt buộc)

- **TRẠNG THÁI HIỆN TẠI: APPROVED** — Kỹ sư đã duyệt Plan. Chuyển sang `EXECUTION.md`.
