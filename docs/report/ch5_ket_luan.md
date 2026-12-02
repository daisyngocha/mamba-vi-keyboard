# Chương 5. Kết luận và hướng phát triển

> **Bản nháp 01/12** (Ngọc Hà review). Số liệu từ Chương 4 (khóa ở `results-v1.1`).

## 5.1. Kết luận

Nhóm đã cài đặt và so sánh Mamba với một Transformer kiểu GPT có cùng số tham số (khoảng 7,2 triệu), cùng dữ liệu và cùng ngân sách huấn luyện, trên bài toán gợi ý từ tiếng Việt cho bàn phím: hoàn thành từ đang gõ và gợi ý từ tiếp theo, bằng mô hình ngôn ngữ mức ký tự huấn luyện từ đầu trên Wikipedia tiếng Việt. Từ 12 lượt huấn luyện (8,5 giờ GPU T4) và các phép đo trên GPU lẫn CPU, nhóm rút ra:

1. **Độ chính xác (Câu hỏi 1).** Ở ngữ cảnh ngắn (256 ký tự) hai mô hình ngang nhau. Ở ngữ cảnh 1.024–4.096 ký tự, Transformer chính xác hơn ổn định qua 3 seed: BPC thấp hơn 0,05–0,07 bit, Top-3 cao hơn khoảng 1,5 điểm, tiết kiệm thêm khoảng 2 phím trên 100 phím gõ. Khoảng cách không do Mamba chưa học đủ: huấn luyện gấp đôi làm khoảng cách lớn hơn. Nguyên nhân là Transformer chép lại được chuỗi lặp trong ngữ cảnh, còn Mamba phải nén ngữ cảnh vào trạng thái cố định.
2. **Chi phí huấn luyện (Câu hỏi 2).** Tốc độ huấn luyện của Mamba gần như không đổi theo độ dài chuỗi, của Transformer giảm dần; Mamba nhanh hơn từ khoảng 4.096 ký tự trở lên (gấp 2,45 lần ở 16.384). Với chuỗi ngắn, Transformer nhanh gần gấp đôi. Bộ nhớ huấn luyện như nhau trong cấu hình của nhóm.
3. **Chạy trên thiết bị (Câu hỏi 3).** Trên CPU 1 luồng, Mamba phản hồi mỗi phím trong 43–50 ms bất kể văn bản đã gõ dài bao nhiêu, với trạng thái cố định 0,45 MB; Transformer chậm dần theo văn bản (96 ms ở 256 ký tự, 2,3 giây ở 8.192 ký tự) và KV cache tăng tuyến tính. Transformer còn không dùng được ngữ cảnh dài hơn độ dài lúc huấn luyện (Top-3 rơi từ 60% xuống 16%), trong khi Mamba giữ nguyên độ chính xác tới ngữ cảnh dài gấp 16 lần.

Kết quả cho thấy một sự đánh đổi: **Transformer chính xác hơn trong phạm vi độ dài đã huấn luyện; Mamba hiệu quả hơn hẳn khi chạy trên thiết bị và ổn định với văn bản dài.** Với bàn phím điện thoại, nơi mỗi phím cần phản hồi nhanh trên CPU và văn bản có thể dài, nhóm đánh giá Mamba là lựa chọn phù hợp hơn, đổi lại độ chính xác thấp hơn khoảng 1–1,5 điểm Top-3.

## 5.2. Hạn chế

- **Dữ liệu:** chỉ Wikipedia tiếng Việt, văn bách khoa, khác văn phong tin nhắn trên bàn phím; nhiều danh sách và tên riêng lặp lại, có thể làm lợi thế chép chuỗi của Transformer lớn hơn so với văn bản hội thoại. Tập kiểm tra chỉ 107 bài viết.
- **Quy mô:** mô hình 7,2 triệu tham số, 200 triệu ký tự huấn luyện (khoảng 4 lượt qua dữ liệu); kết luận về độ chính xác có thể khác ở quy mô lớn hơn, nơi bài báo Mamba cho thấy hai kiến trúc ngang nhau.
- **Thống kê:** 3 seed ở L = 1.024, 1 seed ở các cấu hình khác; thí nghiệm ngân sách huấn luyện chỉ ở L = 256 và lặp lại cùng dữ liệu (400 triệu ký tự là khoảng 8 lượt qua 50 triệu ký tự).
- **Đo trên thiết bị:** dùng CPU Kaggle (Xeon) làm điều kiện gần điện thoại, chưa đo trên điện thoại thật; con số tuyệt đối sẽ khác.
- **Cài đặt:** beam search chép KV cache cho từng nhánh làm Transformer chậm thêm khi văn bản dài; Mamba trên CPU dùng bản PyTorch thuần nên nạp sẵn văn bản dài chậm. Transformer là baseline thông thường, chưa áp dụng các kỹ thuật mở rộng ngữ cảnh cho RoPE hay cache trượt.
- **Từ vựng:** một số chữ hoa có dấu hiếm bị gộp vào `<unk>`, các từ mở đầu bằng chúng không thể được gợi ý đúng.

## 5.3. Hướng phát triển

- **Dữ liệu gần với bàn phím hơn:** bổ sung văn bản hội thoại, tin nhắn, bình luận để kiểm tra lại kết luận Câu hỏi 1 khi ít chuỗi lặp hơn.
- **Kết hợp hai kiến trúc:** mô hình lai (vài layer attention xen giữa các block Mamba) có thể giữ khả năng chép chuỗi của attention với chi phí gần Mamba; Mamba-2 cho lõi nhanh hơn.
- **Đưa lên thiết bị thật:** lượng tử hóa (int8), xuất sang định dạng chạy trên di động và đo độ trễ, bộ nhớ, pin trên điện thoại; cài beam search chia sẻ trạng thái giữa các nhánh.
- **Cá nhân hóa:** cập nhật trạng thái Mamba theo văn bản riêng của người dùng mà không tốn thêm bộ nhớ.
- **Ứng dụng khác của cùng mô hình mức ký tự:** tự hoàn thành văn bản chuyên ngành (ví dụ hồ sơ bảo hiểm, y tế), phát hiện lỗi chính tả, thêm dấu tiếng Việt tự động, hậu xử lý kết quả OCR.
