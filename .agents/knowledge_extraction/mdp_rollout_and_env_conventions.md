---
title: Knowledge Extraction — RL Rollout, Namespace & Visualization Conventions
doc_type: Knowledge Extraction
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-15
updated: 2026-12-15
version: 0.1.0
status: verified
---

# Knowledge Extraction: `mdp_action0_rollout`

## 1. Shared `src` Namespace Package Collision in Editable Virtualenv

- **Category:** Project Convention / Debugging
- **Description:** Trong virtualenv hiện tại (`anything`), tên package `src` đang là namespace package dùng chung giữa nhiều dự án cài editable (`Mario_Reinforcement_Learning/src`, `Deeplearning-UTH/src`, `fast_run/src`), còn `Mario_Reinforcement.egg-info/top_level.txt` đang rỗng. Nếu chạy script trong thư mục con (vd `python knowledge/mdp/script.py`), `sys.path[0]` là thư mục chứa script nên Python có thể import nhầm `src.*` từ dự án khác.
- **Evidence:** Kiểm tra trực tiếp `src.__path__` trước khi code và xác minh bằng `test_imports_resolve_to_workspace_src` (chạy thành công từ cả repo root và thư mục con `knowledge/mdp/`).
- **Recommendation:** Không tạo `src/__init__.py` tùy tiện nếu còn dùng chung venv; trong entrypoint scripts hãy xác định `REPO_ROOT` bằng cách tìm ngược theo `pyproject.toml` (`next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())`) thay vì hardcode `parents[k]` để tránh gãy khi di chuyển thư mục.

---

## 2. Plot $s_0 \to s_T$ (Including Post-Step `next_state`) for Terminal Threshold Visibility

- **Category:** Model Engineering / Visualization
- **Description:** Trong một transition $(s_t, a_t, r_t, s_{t+1}, \text{terminated})$, trạng thái trước hành động $s_{T-1}$ ở bước cuối cùng vẫn nằm *trong* vùng an toàn (vd $|\theta| < 12^\circ$); chính $s_T = \text{next\_state}$ mới là điểm vượt ngưỡng gây `terminated=True`. Nếu chỉ vẽ `tr.state` thì đường đồ thị không bao giờ chạm/vượt đường ngưỡng kết thúc.
- **Evidence:** Xác minh trực tiếp trên `CartPole-v1` (`seed=42`, Episode 0): tại `step=7`, `s_theta = +9.60°` còn `s2_theta = +12.13°` (`terminated=True`), được hiển thị rõ tại `knowledge/mdp/outputs/mdp_action0_rollout/mdp_action0_trajectories.png`.
- **Recommendation:** Khi vẽ trajectory trạng thái theo thời gian cho RL, luôn ghép `[initial_state, *[tr.next_state for tr in transitions]]` trên trục $t \in [0, T]$ và đánh dấu điểm `terminated` tại $t = T$.

---

## 3. Avoid Dotted `unittest` Import Under Singular `test/` Directory

- **Category:** Coding Standard / Testing
- **Description:** Thư mục gốc của repo đặt tên `test/` (số ít, không có `__init__.py`), trùng tên với package built-in `test` của Python stdlib. Gọi `python -m unittest test.<module>` sẽ load nhầm stdlib `test` và báo `ModuleNotFoundError`.
- **Evidence:** Quan sát thực tế trong pha Testing (`.agents/tests/mdp_action0_rollout.md`): `python -m unittest test.test_mdp_rollout...` lỗi import, trong khi `python -m unittest discover -s test -p "test_mdp_rollout.py" -v` và `python test/test_mdp_rollout.py -v` chạy pass `5/5`.
- **Recommendation:** Luôn chạy test trong repo này bằng `python -m unittest discover -s test -p "test_*.py" -v`, hoặc cân nhắc đổi tên thư mục thành `tests/` theo chuẩn `PROJECT_RULE.md` ở một task tái cấu trúc riêng khi Kỹ sư duyệt.

---

## Suggested Documentation Updates (Chưa tự ý chỉnh sửa)

- `README.md`: Bổ sung lệnh chạy test chuẩn (`python -m unittest discover -s test -p "test_*.py" -v`) và lưu ý về cấu trúc `src/rl/` + `src/evaluation/`.
- `PROJECT_RULE.md`: Cập nhật cây thư mục thực tế của repo `Mario_Reinforcement_Learning` (đã có `src/rl/`, `src/evaluation/`, `knowledge/mdp/`, `test/`, `labs/`, `temp/`).
