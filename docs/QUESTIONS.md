---
title: General Engineering & Tooling Questions (Outside Specific Lab Theory)
doc_type: General Q&A
author: notworLe
ai_assisted: true
ai_agent: Antigravity
created: 2026-12-21
updated: 2026-12-21
version: 1.0.0
status: active
---

# TỔNG HỢP CÂU HỎI NGOÀI LỀ & KỸ THUẬT LẬP TRÌNH (`docs/QUESTIONS.md`)

> File này lưu các câu hỏi về **kỹ thuật lập trình, tổ chức code, Pygame, HTML/PDF, quy trình chạy thực nghiệm** phát sinh ngoài phạm vi lý thuyết chấm điểm của từng Lab (câu hỏi chuyên về Lab 1 nằm riêng tại [`labs/lab1/docs/QUESTIONS.md`](../labs/lab1/docs/QUESTIONS.md)).

---

### Q1. Tại sao `cart_poly.py` và `mountain_car.py` bắt nút đóng (X) và phím `ESC` bằng Pygame mà không cần `threading`?
- Cả hai script chạy hoàn toàn **đơn luồng (single-threaded)**.
- Hệ điều hành tự đẩy mọi thao tác chuột/phím vào **Event Queue (hàng đợi sự kiện)** chạy nền; ở mỗi frame (`30` FPS theo `clock.tick(30)`), vòng lặp `while running:` gọi `pygame.event.get()` để kiểm tra `pygame.QUIT` (nút X) hoặc `pygame.K_ESCAPE` rồi đặt `running = False` thoát sạch (`env.close()`, `pygame.quit()`).
- **Lưu ý:** Nếu bỏ `pygame.event.get()`, bấm nút X sẽ không thoát và Windows báo cửa sổ *"Not Responding"*. Đồng thời thư viện SDL/Pygame bắt buộc xử lý event và hiển thị trên **Main Thread**, không dùng thread phụ.

---

### Q2. Cơ chế nhúng ảnh trực tiếp vào 1 file HTML (`final_report.html`) không cần thư mục `assets/` hoạt động thế nào?
- Dùng **Data URI kết hợp mã hóa Base64**: `<img src="data:image/png;base64,...">`.
- Thay vì đưa đường dẫn file (`static/dynamic path`), toàn bộ byte nhị phân của ảnh PNG được mã hóa thành chuỗi ký tự text an toàn và nhét thẳng vào thuộc tính `src`. Trình duyệt thấy tiền tố `data:` sẽ tự giải mã ngược thành ảnh trong RAM và hiển thị, không phụ thuộc đường dẫn hay Internet.
- **Đánh đổi:** Rất tiện khi gửi báo cáo 1 file độc lập, nhưng **tăng dung lượng ~33%** (ví dụ `1.06 MB` ảnh gốc → `1.40 MB` Base64), không cache riêng từng ảnh và không `lazy-load` được nên không dùng cho ảnh lớn trên web production.

---

### Q3. Phân biệt script demo (`cart_poly.py`, `mountain_car.py`) vs script đánh giá (`random_agent.py`): cấu trúc vòng lặp `for` + `while`, lưu data và vẽ biểu đồ ở đâu?
1. **Vai trò từng script:**
   - [`cart_poly.py`](../labs/lab1/scripts/cart_poly.py) và [`mountain_car.py`](../labs/lab1/scripts/mountain_car.py): **script demo trực quan** cho Mục 2 — mở cửa sổ Pygame có HUD chạy chậm `30` FPS để mắt người quan sát state, action, reward và điều kiện dừng.
   - [`random_agent.py`](../labs/lab1/scripts/random_agent.py): **script thực nghiệm & vẽ đồ thị** cho Mục 3 — tắt hoàn toàn cửa sổ render (`gym.make(env_id)`) để chạy nhanh `200` episodes trong `< 0.1s`.
2. **Tại sao không thay `while` bằng `for N_EPISODE`, mà phải lồng `for` bên ngoài `while`?**
   - **Vòng `for ep in range(num_episodes)` (bên ngoài):** đếm đủ `200` ván chơi, đầu mỗi ván gọi `env.reset(seed=seed + ep)`.
   - **Vòng `while True` (bên trong):** chạy từng bước (`env.step(action)`) trong **1 ván** đến khi `terminated or truncated` mới `break`, vì không thể biết trước ván đó dài `9` bước hay `91` bước.
3. **Lưu data kiểu gì, ở đâu?**
   - Trong `evaluate_random_agent()` của [`random_agent.py`](../labs/lab1/scripts/random_agent.py), cuối mỗi ván chỉ cần lưu tổng điểm vào **mảng NumPy 1 chiều trong RAM**: `episode_rewards = np.zeros(num_episodes)` → `episode_rewards[ep] = total_reward` (không cần ghi CSV vì chỉ có 200 con số để tính thống kê và vẽ ngay).
4. **Vẽ biểu đồ ở đâu, làm sao?**
   - Ngay trong hàm `plot_learning_curve()` của [`random_agent.py`](../labs/lab1/scripts/random_agent.py): dùng `matplotlib.pyplot` vẽ 4 đường từ mảng `rewards` (điểm từng ván, trung bình trượt `20` ván bằng `np.convolve`, trung bình tích lũy bằng `np.cumsum(rewards) / episodes`, đường trung bình tổng) rồi xuất PNG bằng `plt.savefig()` vào [`labs/lab1/outputs/phase1/`](../labs/lab1/outputs/phase1/).
