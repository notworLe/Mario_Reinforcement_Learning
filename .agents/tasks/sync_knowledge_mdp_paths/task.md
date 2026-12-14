---
title: Sync Paths & References After Moving MDP Experiments to knowledge/mdp/
doc_type: Task
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: approved
---

# Task: `sync_knowledge_mdp_paths`

## Task Metadata

- **Name:** `sync_knowledge_mdp_paths`
- **Status:** `Done`
- **Owner:** `notworLe`
- **Pipeline:** `MODEL_PIPELINE.md` *(Maintenance / Path Consistency)*
- **Version:** `0.1.0`
- **Priority:** `High`

---

## Objective

Đồng bộ toàn bộ đường dẫn `REPO_ROOT`, `DEFAULT_OUTPUT_DIR`, lệnh chạy CLI và liên kết tài liệu sau khi Kỹ sư di chuyển toàn bộ cụm thực nghiệm MDP (`README.md`, 3 script rollout và thư mục `outputs/`) từ `temp/` & `docs/mdp/` sang `knowledge/mdp/`.

---

## Background

Kỹ sư vừa tái cấu trúc vị trí lưu các thí nghiệm MDP vào `knowledge/mdp/` (sâu 2 cấp so với thư mục gốc dự án):
- `knowledge/mdp/README.md`
- `knowledge/mdp/mdp_action0_rollout.py`
- `knowledge/mdp/mdp_angle_velocity_rollout.py`
- `knowledge/mdp/mdp_full_state_rollout.py`
- `knowledge/mdp/outputs/{mdp_action0_rollout, mdp_angle_velocity_rollout, mdp_full_state_rollout}/`

Do thay đổi độ sâu thư mục và tên thư mục chứa:
1. Cả 3 script trong `knowledge/mdp/` đang dùng `Path(__file__).resolve().parents[1]` (chỉ lên tới `knowledge/` thay vì root repo) và `DEFAULT_OUTPUT_DIR = REPO_ROOT / "temp" / "outputs" / ...` → sẽ lỗi import `src` và ghi nhầm output quay lại `temp/`.
2. `knowledge/mdp/README.md` vẫn đang trỏ link tương đối và lệnh chạy sang `temp/` & `../../temp/outputs/`.
3. Các ghi chú tri thức sống trong `.agents/knowledge_extraction/` còn tham chiếu đường dẫn cũ `temp/outputs/`.

---

## Acceptance Criteria

- Cả 3 script trong `knowledge/mdp/` tự xác định đúng `REPO_ROOT` (tìm lên thư mục chứa `pyproject.toml`, không phụ thuộc cứng số cấp thư mục) và mặc định xuất kết quả vào `knowledge/mdp/outputs/<run_name>/`.
- Chạy thành công cả 3 script từ cả thư mục gốc dự án lẫn từ bên trong `knowledge/mdp/` mà không lỗi import `src` và không tạo lại `temp/outputs/`.
- Toàn bộ link tương đối và lệnh CLI trong `knowledge/mdp/README.md` nhất quán 100% với vị trí `knowledge/mdp/` và tồn tại file đích thật.
- Bộ test `test/test_mdp_rollout.py` PASS toàn bộ (kèm kiểm tra đường dẫn cho 3 script trong `knowledge/mdp/`).

---

## Assumptions

1. Không chỉnh sửa các file lịch sử đã đóng trong `.agents/logs/`, `.agents/tests/`, `.agents/tasks/` của các task trước (giữ nguyên tính bất biến lịch sử thực thi); chỉ cập nhật 2 file tri thức đang dùng lại trong `.agents/knowledge_extraction/`.
2. Thay `parents[1]` cứng bằng helper tìm thư mục gốc theo `pyproject.toml` trong cả 3 script `knowledge/mdp/mdp_*_rollout.py` để tránh gãy lại nếu Kỹ sư di chuyển thư mục lần nữa.
3. Không đụng tới `src/rl/*`, `src/evaluation/*`, `temp/temp1.py`, `docs/learning/*`, `labs/*`.

---

## Validation Checklist

- [x] Đã rà soát toàn bộ vị trí mới trong `knowledge/mdp/` và quét tất cả tham chiếu cũ
- [x] Xác định rõ lỗi gãy `REPO_ROOT` (`parents[1]` → root theo `pyproject.toml`) và `DEFAULT_OUTPUT_DIR`
- [x] Kỹ sư duyệt `plan.md`
