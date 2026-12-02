# Chương 1. Giới thiệu

> **Bản nháp 01/12** (TN review). Đánh số theo file Word `Mamba_BaoCao_TongHop_v1.docx`. Chương này không nêu số kết
> quả; kết quả ở Chương 4, kết luận ở Chương 5. Nguồn: *Mô tả bài toán thực nghiệm (v1)* mục 1, 3, 7; `docs/decisions.md`.

## 1.1. Đặt vấn đề

Khi gõ trên điện thoại, bàn phím hiển thị ba từ gợi ý phía trên; người dùng chạm để chọn thay vì gõ hết từ. Mô hình đưa ra gợi ý phải chạy ngay trên máy sau **mỗi** lần gõ phím, nên phải nhỏ, phản hồi tức thì và tốn ít bộ nhớ, kể cả khi văn bản đã gõ dài dần.

Mô hình ngôn ngữ phổ biến nhất hiện nay, Transformer, không thật hợp với ràng buộc này. Khi sinh, mỗi ký tự mới phải "nhìn lại" toàn bộ văn bản đã gõ qua KV cache, nên bộ nhớ và thời gian xử lý mỗi phím tăng theo độ dài văn bản. Khi huấn luyện, chi phí attention tăng bậc hai theo độ dài chuỗi.

Mamba (Gu & Dao, 2023) là một mô hình không gian trạng thái có chọn lọc: nó nén toàn bộ văn bản đã đọc vào một trạng thái có kích thước cố định, nên chi phí mỗi ký tự mới không đổi và chi phí huấn luyện tăng tuyến tính theo độ dài chuỗi. Bài báo cho thấy Mamba theo kịp Transformer ở mô hình hóa ngôn ngữ quy mô 125 triệu – 1,3 tỷ tham số. Câu hỏi đặt ra cho bài tập lớn là: ở quy mô rất nhỏ, đủ để chạy trên điện thoại, và với một ứng dụng cụ thể là bàn phím tiếng Việt, thay Transformer bằng Mamba thì được gì và mất gì.

## 1.2. Bài toán

Nhóm xây mô hình gợi ý từ tiếng Việt cho bàn phím với hai chức năng (Bảng 1.1). "Từ" được hiểu là âm tiết, tách theo dấu cách.

**Bảng 1.1.** Hai chức năng gợi ý từ và ví dụ

| Chức năng | Người dùng đã gõ | 3 gợi ý |
|---|---|---|
| (a) Hoàn thành từ đang gõ | Hôm nay trời đ | đẹp · đang · đã |
| (b) Gợi ý từ tiếp theo | Hôm nay trời␣ | mưa · nắng · đẹp |

**Cách làm.** Nhóm huấn luyện từ đầu một mô hình ngôn ngữ mức ký tự trên Wikipedia tiếng Việt. Để ra gợi ý, mô hình sinh tiếp từng ký tự bằng beam search cho tới ký tự kết thúc từ, rồi lấy 3 từ có xác suất cao nhất. Mức ký tự được chọn vì bàn phím phải gợi ý được cả khi từ mới gõ dở (chức năng a), và vì từ vựng ký tự nhỏ (275 ký tự) giúp mô hình gọn.

## 1.3. Mục tiêu

1. Cài đặt Mamba và một Transformer kiểu GPT có **cùng số tham số** (≈ 7,2 triệu), dùng chung mọi thành phần trừ phần lõi.
2. Huấn luyện cả hai trên cùng dữ liệu, cùng ngân sách huấn luyện, ở nhiều độ dài ngữ cảnh khác nhau.
3. So sánh hai mô hình theo đúng yêu cầu đề bài: độ chính xác, tốc độ huấn luyện và bộ nhớ; và theo ràng buộc của bàn phím: độ trễ mỗi lần gõ phím, bộ nhớ khi văn bản đã gõ dài dần.
4. Làm demo bàn phím chạy hai mô hình song song để minh họa kết quả.

## 1.4. Câu hỏi nghiên cứu

Với cùng số tham số và cùng dữ liệu:

- **Câu hỏi 1 – Độ chính xác.** Gợi ý của Mamba có chính xác bằng Transformer không?
- **Câu hỏi 2 – Chi phí huấn luyện.** Tốc độ huấn luyện và bộ nhớ thay đổi ra sao khi độ dài ngữ cảnh huấn luyện tăng dần?
- **Câu hỏi 3 – Chạy trên thiết bị.** Mô hình nào phù hợp hơn để chạy trên thiết bị, xét độ trễ mỗi lần gõ phím và bộ nhớ khi văn bản đã gõ dài dần?

Ngoài ba câu hỏi chính, nhóm làm thêm các thí nghiệm khám phá để giải thích kết quả: ngữ cảnh dài có giúp gợi ý tốt hơn không, mô hình nào ngoại suy được khi văn bản dài hơn độ dài lúc huấn luyện, và mô hình sai ở loại lỗi nào.

**Bảng 1.2.** Câu hỏi nghiên cứu, thí nghiệm và chỉ số đánh giá chính

| Câu hỏi | Thí nghiệm | Chỉ số chính | Mục |
|---|---|---|---|
| Câu hỏi 1 | Chấm 10 lượt huấn luyện (2 mô hình × L ∈ {256; 1.024; 4.096}, 3 seed ở L = 1.024) trên tập kiểm tra | BPC, Top-1/Top-3 cho chức năng (a), (b), tỷ lệ tiết kiệm phím gõ (KSR); kiểm định ghép cặp | 4.3 |
| Câu hỏi 2 | Đo bước huấn luyện theo L (256 → 16.384) và thời gian huấn luyện thực tế | Ký tự/giây, bộ nhớ GPU đỉnh, giờ GPU | 4.4 |
| Câu hỏi 3 | Nạp sẵn văn bản dài T (256 → 8.192 ký tự) rồi gõ tiếp 50 phím, trên GPU T4 và CPU 1 luồng | ms mỗi phím (cập nhật trạng thái + 3 gợi ý), kích thước trạng thái, kích thước mô hình | 4.5 |
| Khám phá | Ngoại suy độ dài; BPC từng đoạn theo mức lặp; độ nhạy ngân sách huấn luyện; phân loại lỗi | Top-3, BPC theo ngữ cảnh khi gợi ý; Δ BPC theo nhóm; tỷ lệ từng loại lỗi | 4.6, 4.8 |

## 1.5. Phạm vi và giới hạn

- **Dữ liệu:** chỉ Wikipedia tiếng Việt (bản 01/11/2023, giấy phép CC BY-SA), 50 triệu ký tự huấn luyện. Văn phong bách khoa, khác văn phong tin nhắn.
- **Mô hình:** khoảng 7,2 triệu tham số, huấn luyện từ đầu, 200 triệu ký tự mỗi lượt (khoảng 4 lượt qua dữ liệu), trên GPU Tesla T4 của Kaggle. Không dùng mô hình huấn luyện sẵn.
- **Đo trên thiết bị:** dùng CPU 1 luồng của Kaggle làm điều kiện gần với điện thoại; nhóm không triển khai lên điện thoại thật.
- **Ngoài phạm vi:** bộ gõ Telex/VNI, sửa lỗi chính tả, cá nhân hóa theo người dùng, nén hay lượng tử hóa mô hình.

## 1.6. Đóng góp của nhóm

1. **Pipeline dữ liệu tiếng Việt mức ký tự:** lọc bài sơ khai, chuẩn hóa NFC, giữ chữ hoa, chia tập theo bài viết, tập mô phỏng gõ phím 2.000 vị trí.
2. **Hai mô hình cân bằng tham số** (lệch 0,18%) với chung giao diện sinh từng ký tự (`step`, `prefill`), đã kiểm chứng: sinh từng bước cho cùng kết quả với chạy cả chuỗi.
3. **Giao thức so sánh công bằng:** cùng dữ liệu, cùng ngân sách huấn luyện, cùng phần cứng, cùng cấu hình gợi ý; kết luận dựa trên kiểm định ghép cặp và 3 seed.
4. **Bộ đánh giá cho bàn phím:** beam search gợi ý top-3 (kiểm chứng bằng vét cạn), Top-k, KSR, độ trễ mỗi phím, phân loại lỗi đặc thù tiếng Việt.
5. **Demo bàn phím** chạy hai mô hình song song trên CPU, hiển thị gợi ý và độ trễ sau mỗi lần gõ.

Mã nguồn: github.com/daisyngocha/mamba-vi-keyboard. Mọi thư viện, dữ liệu dùng lại được liệt kê ở mục Tài liệu tham khảo.

## 1.7. Bố cục báo cáo

Chương 2 tóm tắt cơ sở lý thuyết cần để đọc kết quả: mô hình ngôn ngữ mức ký tự, Transformer, mô hình không gian trạng thái và Mamba. Chương 3 trình bày dữ liệu, hai mô hình, cách sinh gợi ý và demo. Chương 4 mô tả thiết lập thực nghiệm và trả lời Câu hỏi 1–3, kèm các thí nghiệm khám phá và phân tích lỗi. Chương 5 nêu kết luận, hạn chế và hướng phát triển.

## Tài liệu trích dẫn trong chương
- Gu, A., & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. arXiv:2312.00752.
