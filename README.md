# Mario_Reinforcement_Learning

## Installation

```powershell
pip install -e .          # cài project + dependencies (editable)
pip install -e ".[dev]"   # cài thêm nhóm dev
```

## Project Structure

```text
Mario_Reinforcement_Learning/
├── src/                    # Core RL & evaluation tái sử dụng (src/rl/, src/evaluation/)
├── labs/                   # Bài nộp Lab theo khuôn thống nhất
│   ├── lab1/               # docs/, scripts/, outputs/{phase1,phase2,phase3}/
│   └── lab2/               # docs/, scripts/, outputs/
├── learning/               # Tài liệu, hướng dẫn, thực nghiệm & notebook tự học
│   ├── notes/              # Ghi chú lý thuyết cốt lõi (01..04_*.md)
│   ├── tutorial/           # Hướng dẫn API (gymnasium/)
│   ├── mdp/                # Thực nghiệm tự học MDP (docs/, scripts/, outputs/)
│   └── notebooks/          # Jupyter notebooks (markov.ipynb)
├── docs/                   # Tài liệu thiết kế dự án (DEFINE.md, DESIGN.md)
├── data/                   # Raw datasets (file .npz nặng bị gitignore, giữ metadata & sha256)
└── test/                   # Unit & integration tests
```

## Verification

```powershell
python -m unittest discover -s test -p "test_*.py" -v
```
