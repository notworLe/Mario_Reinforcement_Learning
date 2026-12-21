---
title: Repository Structure Cleanup — Standardize labs/lab<N>/scripts and Consolidate learning/
doc_type: Task
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-21
updated: 2026-12-21
version: 1.0.0
status: done
---

# Task: `repo_structure_cleanup`

## Task Metadata

- **Name:** `repo_structure_cleanup`
- **Status:** `Done`
- **Owner:** `notworLe`
- **Pipeline:** `PROJECT_RULE.md` *(Repository Structure & Hygiene Refactoring)*
- **Version:** `1.0.0`
- **Priority:** `Medium`

---

## Objective

Chuẩn hóa toàn bộ cấu trúc thư mục của repo theo 2 yêu cầu của Kỹ sư:
1. Mỗi bài lab tuân theo khuôn thống nhất **`labs/lab<N>/{docs, scripts, outputs}`** (`labs/lab1` và khởi tạo sẵn `labs/lab2`).
2. Gom toàn bộ script, tài liệu ghi chú, tutorial và notebook tự học không trực tiếp thuộc bài nộp `lab1` vào một thư mục gốc duy nhất **`learning/`** (thay thế sự phân tán của `knowledge/`, `docs/learning/`, `docs/tutorial/`, `notebooks/`, và prototype `labs/lab1/mdp_cartpole.py`).
3. Dọn file trùng lặp/rác xuất cục bộ, bổ sung `.gitignore`, cập nhật toàn bộ đường dẫn trong scripts/docs/tests và xác minh `24/24` tests PASS.

---

## Scope

- **In Scope:** `labs/lab1/`, `labs/lab2/`, `learning/` (gộp từ `knowledge/`, `docs/learning/`, `docs/tutorial/`, `notebooks/`), `docs/` (chỉ giữ `DEFINE.md`, `DESIGN.md`), `.gitignore`, `README.md`, `test/test_*.py`.
- **Out of Scope:** Không sửa logic thuật toán trong `src/rl/` và `src/evaluation/`; không sửa dữ liệu kết quả `.npy`/`.npz`/`.csv`/`.json` của Lab 1.

---

## Validation Checklist

- [x] Kỹ sư duyệt `plan.md` trước khi di chuyển/xóa file
- [x] Toàn bộ `24/24` unit tests PASS (`python -m unittest discover -s test -p "test_*.py" -v`)
- [x] `0` broken links trên tất cả các file `.md` trong `labs/lab1/docs/` và `learning/`
- [x] `git status` sạch, không còn `.idea/`, `temp/`, `.zip`, `.pdf` export rác bị untracked
