---
title: Learning Notes Index
doc_type: Learning
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-13
updated: 2026-12-14
version: 0.1.3
status: draft
---

# Ghi chú học tập (Mario Reinforcement Learning)

Thư mục này lưu các kiến thức lý thuyết, khái niệm cốt lõi và giải đáp câu hỏi trong quá trình tự học RL để làm dự án Mario.

> Tài liệu hướng dẫn thao tác & tra cứu API nằm tại [`learning/tutorial/gymnasium/README.md`](../tutorial/gymnasium/README.md); các thí nghiệm tự học MDP nằm tại [`learning/mdp/docs/README.md`](../mdp/docs/README.md).

---

## Danh sách bài học

| STT | Chủ đề | Nội dung chính | Tài liệu |
| :--- | :--- | :--- | :--- |
| 01 | Khái niệm cốt lõi Gymnasium & RL | Vòng lặp Agent–Env, `Space` (`Discrete` vs `Box`), `State` vs `Observation`, `reward`, `terminated` vs `truncated`, Wrappers cho ảnh Mario | [`01_gymnasium_concepts.md`](01_gymnasium_concepts.md) |
| 02 | Random Agent Baseline (Lab 1) | Thực nghiệm Random Agent 200 episodes trên `CartPole-v1`, phân tích learning curve, hội tụ & lý do cần Policy học được | [`02_random_agent_baseline.md`](02_random_agent_baseline.md) |
| 03 | MDP (Markov Decision Process) | 5 thành phần $(S, A, P, R, \gamma)$, tính chất Markov, cách áp dụng vào code (Model-Based Lab 1 vs Model-Free Mario) | [`03_mdp_fundamentals.md`](03_mdp_fundamentals.md) |
| 04 | Discretization & Model-Based MDP | Giải nghĩa `transition (s, a, r, s')`, `samples`, `visited states`, `avg samples/(s,a)`, $\hat{R}(s,a)$ và trade-off bins/samples | [`04_discretization_and_model_based_mdp.md`](04_discretization_and_model_based_mdp.md) |
