---
title: Plan — Repository Structure Cleanup (labs/lab<N>/scripts & learning/)
doc_type: Plan
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-21
updated: 2026-12-21
version: 1.0.0
status: approved
---

# Plan: `repo_structure_cleanup`

## Target Directory Architecture

```text
Mario_Reinforcement_Learning/
├── src/                        # Core tái sử dụng (không sửa logic)
├── labs/
│   ├── lab1/
│   │   ├── docs/               # QUESTION.md, PHASE1..3.md, final_report.{md,html}
│   │   ├── scripts/            # main.py, mountain_car.py, random_agent.py, phase2_model_audit.py, phase3_dp.py
│   │   └── outputs/            # phase1/ (2 PNG), phase2/, phase3/
│   └── lab2/
│       ├── docs/               # QUESTION.md
│       ├── scripts/
│       └── outputs/
├── learning/                   # Toàn bộ tự học (không thuộc bài nộp Lab 1)
│   ├── notes/                  # Từ docs/learning/* (README.md, 01..04_*.md)
│   ├── tutorial/               # Từ docs/tutorial/* (gymnasium/{README.md, sample.py})
│   ├── mdp/                    # Từ knowledge/mdp/* + labs/lab1/mdp_cartpole.py + mdp_phase2_analysis.png
│   │   ├── docs/               # README.md, discretization_tradeoff.md
│   │   ├── scripts/            # mdp_action0_rollout.py, mdp_angle_velocity_rollout.py,
│   │   │                       # mdp_full_state_rollout.py, mdp_discretization_tradeoff.py, mdp_cartpole_prototype.py
│   │   └── outputs/            # 4 folder outputs + mdp_phase2_analysis.png
│   └── notebooks/              # Từ notebooks/markov.ipynb
├── docs/                       # Chỉ giữ tài liệu thiết kế dự án (DEFINE.md, DESIGN.md)
├── data/                       # Dataset raw (cartpole_500k.npz gitignored)
├── test/                       # Unit tests (cập nhật path mới)
├── .agents/                    # Workflow rules, tasks, tests, logs, knowledge
├── .gitignore                  # Bổ sung .idea/, temp/, *.zip, **/docs/*.pdf
└── README.md                   # Cập nhật sơ đồ thư mục
```

---

## Work Breakdown

1. **Step 1 — Chuẩn hóa `labs/lab1/` & `labs/lab2/`:**
   - Tạo `labs/lab1/scripts/` và `labs/lab1/outputs/phase1/`.
   - Di chuyển `main.py`, `mountain_car.py`, `random_agent.py`, `phase2_model_audit.py`, `phase3_dp.py` → `labs/lab1/scripts/`.
   - Di chuyển `random_agent_learning_curve.png`, `random_agent_mountaincar_v0_learning_curve.png` → `labs/lab1/outputs/phase1/`; cập nhật `output_path` mặc định trong `labs/lab1/scripts/random_agent.py`.
   - Xóa file/folder xuất trùng lặp: `labs/lab1/docs/final_report/` (đã có `final_report.html` Base64 độc lập) và `labs/lab1/docs/final_report.zip`.
   - Di chuyển `labs/lab2/QUESTION.md` → `labs/lab2/docs/QUESTION.md`.
2. **Step 2 — Gom toàn bộ tự học vào `learning/`:**
   - Di chuyển `docs/learning/` → `learning/notes/` và `docs/tutorial/` → `learning/tutorial/`.
   - Tạo `learning/mdp/{docs, scripts, outputs}`:
     - Di chuyển 4 script từ `knowledge/mdp/*.py` + `labs/lab1/mdp_cartpole.py` (đổi tên `mdp_cartpole_prototype.py`) → `learning/mdp/scripts/`.
     - Cập nhật `DEFAULT_OUTPUT_DIR` trong các script sang `Path(__file__).resolve().parent.parent / "outputs" / ...`.
     - Di chuyển `knowledge/mdp/README.md` và `knowledge/mdp/docs/discretization_tradeoff.md` → `learning/mdp/docs/`; xóa file trùng nhầm chỗ `knowledge/mdp/docs/PHASE2.md`.
     - Di chuyển `knowledge/mdp/outputs/*` + `labs/lab1/mdp_phase2_analysis.png` → `learning/mdp/outputs/`.
   - Di chuyển `notebooks/markov.ipynb` → `learning/notebooks/markov.ipynb`; xóa thư mục rỗng `knowledge/` và `notebooks/`.
3. **Step 3 — Cập nhật toàn bộ đường dẫn trong Docs, `.gitignore`, `README.md` & Unit Tests:**
   - Cập nhật mọi link tương đối & lệnh CLI trong `labs/lab1/docs/{PHASE1,PHASE2,PHASE3,final_report}.md` và `learning/{notes,tutorial,mdp/docs}/*.md`.
   - Cập nhật `.gitignore`: thêm `.idea/`, `temp/`, `*.zip`, `**/docs/*.pdf`.
   - Cập nhật path kiểm thử trong `test/{test_mdp_rollout,test_discretization_mdp,test_model_audit,test_phase3_dp}.py`.
   - Cập nhật sơ đồ cấu trúc repo trong `README.md`.
4. **Step 4 — Kiểm thử & Xác minh toàn diện:**
   - Chạy `python -m unittest discover -s test -p "test_*.py" -v` (đảm bảo `24/24` PASS).
   - Quét tự động toàn bộ link `.md` trong `labs/lab1/docs/` và `learning/` (`0` broken links).
   - Chạy smoke test nhanh `labs/lab1/scripts/phase3_dp.py --replot-only` (hoặc `--help`) và `learning/mdp/scripts/mdp_action0_rollout.py --help` để xác nhận import `src/` hoạt động đúng ở vị trí mới.

---

## Risks & Mitigations

- **Lệch độ sâu đường dẫn (`../` → `../../` hoặc `Path(__file__).parent`):**
  - *Mitigation:* Mọi script dùng `REPO_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())`; chạy kiểm tra tự động mọi link Markdown và full unittest suite sau khi di chuyển.
- **File `.pdf` cục bộ (`PHASE2.pdf`, `final_report.pdf`, `discretization_tradeoff.pdf`):**
  - *Mitigation:* Giữ nguyên trên ổ cứng của Kỹ sư (không xóa PDF), chỉ thêm `**/docs/*.pdf` vào `.gitignore` để Git không báo untracked.

---

## Approval Gate (Bắt buộc)

- **TRẠNG THÁI HIỆN TẠI: APPROVED** — Kỹ sư đã duyệt. Bắt đầu thực thi.
