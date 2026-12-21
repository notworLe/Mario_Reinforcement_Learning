---
title: State Discretization & Model-Based MDP từ Samples (Q&A Phase 2)
doc_type: Learning
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-14
updated: 2026-12-14
version: 0.1.0
status: draft
---

# 04. State Discretization & Model-Based MDP từ Samples

Tổng hợp ngắn gọn giải đáp các thuật ngữ cốt lõi khi tự xây dựng Model-Based MDP cho `CartPole-v1` (Phase 2).

---

## 1. Giải thích 5 thuật ngữ cốt lõi

### 1.1. `Transition` `(s, a, r, s')` là gì?
Là **1 bước chuyển trạng thái** tương ứng với đúng **1 lần gọi `env.step(a)`**, gồm 4 thành phần theo trình tự thời gian:
- `s`: trạng thái **trước** khi hành động (vd: `state_id = 4455`).
- `a`: hành động **vừa chọn** (vd: `1` = đẩy Phải).
- `r`: phần thưởng **nhận được** ở bước đó (vd: `+1.0`).
- `s'`: trạng thái **mới sau** khi hành động (vd: `4554`, hoặc `TERM` nếu kết thúc).

### 1.2. `Samples` (mẫu dữ liệu) là gì?
Chính là **tập các transition `(s, a, r, s')` thu thập được** khi cho Agent chạy thử trên môi trường.
- Ví dụ: chạy `10,000` episodes (trung bình ~22.3 bước/ván) → thu được **`223,128` transitions = `223,128` samples**.

### 1.3. `State đã thăm` (`visited_states`) là gì?
Là số ô (bins) mà Agent **thực sự đi qua ít nhất 1 lần** trong tổng số ô lý thuyết.
- Ví dụ với lưới $10^4 = 10{,}000$ ô: sau `10,000` episodes ngẫu nhiên, Agent chỉ đi qua **`664` ô (`6.64%`)**, còn `9,336` ô chưa từng gặp lần nào vì gậy đổ sớm quanh vùng giữa.

### 1.4. `Mẫu trung bình / cặp (s, a)` (`avg_samples_per_sa`) là gì?
Là **số lần thử nghiệm trung bình** trên mỗi cặp `(s, a)` đã thăm *(KHÔNG phải điểm reward)*:

$$\text{Mẫu TB / }(s, a) = \frac{\text{Tổng số transitions}}{\text{Số cặp }(s, a)\text{ đã thăm}}$$

- Cặp `(s, a)` có càng nhiều mẫu thì ước lượng xác suất $\hat{P}(s' \mid s, a)$ càng ổn định.
- Nếu chỉ gặp `1 – 2` lần (như `44.9%` số cặp ở `bins = 10^4`), ước lượng xác suất rất dễ bị nhiễu (tương tự tung đồng xu 1 lần ra ngửa rồi kết luận 100% ra ngửa).

### 1.5. $\hat{R}(s, a)$ là gì?
Là **phần thưởng kỳ vọng (trung bình)** nhận được khi đứng tại trạng thái `s` và thực hiện hành động `a`:

$$\hat{R}(s, a) = \frac{\sum r \text{ tại } (s, a)}{\text{count}(s, a)}$$

- Ở `CartPole-v1`, mọi bước đều thưởng `+1.0` nên $\hat{R}(s, a) = 1.00$ cho mọi cặp `(s, a)` đã thăm.
- Ở game có thưởng ngẫu nhiên hoặc phụ thuộc biến ẩn (như Mario), $\hat{R}(s, a)$ lấy trung bình để phản ánh mức thưởng kỳ vọng tại `(s, a)`.

---

## 2. Trade-off khi chia Bins & Độ chính xác của Model ước lượng

- **Tăng số bins ($B^4$):** Mô tả trạng thái mịn hơn (giảm gom nhầm điểm liên tục vào cùng 1 ô), nhưng số trạng thái tăng theo lũy thừa (**Curse of Dimensionality**) → dữ liệu bị loãng mạnh, nhiều `(s, a)` thiếu mẫu, và tăng chi phí chạy DP.
- **Model $\hat{P}$ ước lượng có chính xác tuyệt đối không? Không**, vì 2 giới hạn:
  1. **Thiếu độ phủ (Coverage thấp):** Random Agent chỉ chạm tới `< 10%` trạng thái nên các vùng biên không có dữ liệu.
  2. **Sai số rời rạc hóa (Discretization aliasing):** Gom nhiều giá trị liên tục khác nhau vào cùng 1 bin làm hệ vật lý tất định bị biến thành phân phối xác suất xấp xỉ.
