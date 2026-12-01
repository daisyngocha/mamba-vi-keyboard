# Chương 2. Dữ liệu

> **Bản nháp 29/11, đã review chéo 01/12**: mọi số khớp `docs/data_notes.md`; trong file Word chương này là **mục 3.2**
> (2.1 → 3.2.1, …; `docs/report/README.md`). Người phụ trách: DL (Cao Thu Hằng) review, sửa văn phong. Số liệu lấy từ `docs/data_notes.md`
> (`meta.json`, `survey/survey.json`, `notebooks/01_explore_data.ipynb`); không nhập tay số mới. Hình ở `docs/figures/`.

## 2.1. Nguồn dữ liệu

Nhóm dùng Wikipedia tiếng Việt từ bộ `wikimedia/wikipedia` trên HuggingFace, cấu hình `20231101.vi` (bản dump ngày 01/11/2023, đã bỏ mã wiki, chỉ còn văn bản thuần). Dữ liệu được đọc dạng luồng (streaming) bằng thư viện `datasets` 4.8.5 và trộn qua bộ đệm 10.000 bài với seed 0. Toàn bộ quy trình nằm trong `data/prepare.py`; lần chạy dùng cho thực nghiệm thực hiện ngày 20/11/2026 trên notebook CPU của Kaggle (114 giây), kết quả lưu ở Kaggle Dataset `mamba-btl-data` để mọi thành viên huấn luyện trên cùng một bản dữ liệu.

Wikipedia được phát hành theo giấy phép CC BY-SA, vì vậy nguồn được ghi trong báo cáo, slide và `docs/references.md`.

## 2.2. Khảo sát ban đầu và tiêu chí lọc

Trước khi chốt cách lọc, nhóm khảo sát 5.000 bài đầu luồng (Bảng 2.1, Hình 2.1).

**Bảng 2.1.** Khảo sát 5.000 bài đầu luồng, trước khi lọc

| Chỉ số | Giá trị |
|---|---|
| Độ dài trung vị | 178 ký tự |
| Phân vị 10 / 25 / 75 / 90 / 99 | 138 / 146 / 191 / 203 / 253 ký tự |
| Độ dài trung bình | 175 ký tự |
| Tỷ lệ bài dưới 2.000 ký tự | 99,94% (chiếm 98,9% tổng số ký tự) |
| Số ký tự khác nhau | 188 |
| Số ký tự cần để phủ 99% / 99,9% / 99,99% | 69 / 106 / 147 |

![Hình 2.1](../figures/length_hist_survey.png)

**Hình 2.1.** Phân bố độ dài (thang log10) của 5.000 bài đầu luồng; đường đỏ là ngưỡng 2.000 ký tự.

Phân bố có hai đỉnh hẹp quanh khoảng 140 và 190 ký tự, gần như không có bài nào vượt 2.000 ký tự. Đây là dấu hiệu của các bài sơ khai do bot tạo theo cùng một khuôn mẫu; trên Wikipedia tiếng Việt, loại bài này phần lớn viết về các loài sinh vật. Nếu giữ lại, mô hình sẽ chủ yếu học thuộc vài khuôn câu lặp lại thay vì văn bản tự nhiên. Vì vậy nhóm chỉ giữ bài có **từ 2.000 ký tự trở lên**.

## 2.3. Lọc, làm sạch và thu thập

Mỗi bài được làm sạch theo ba bước: chuẩn hóa Unicode về dạng **NFC** (bắt buộc với tiếng Việt, vì một chữ có dấu có thể được biểu diễn bằng một ký tự dựng sẵn hoặc bằng chữ gốc cộng dấu tổ hợp), bỏ ký tự vô hình (zero-width, soft hyphen), gộp khoảng trắng liên tiếp và bỏ dòng trống. Nhóm **giữ nguyên chữ hoa** (quyết định Q2): bàn phím thật phải gợi ý đúng cả tên riêng và chữ đầu câu.

Quá trình thu thập dừng khi đủ dung lượng ba tập (Bảng 2.2).

**Bảng 2.2.** Kết quả lọc

| Bước | Số bài |
|---|---|
| Đã duyệt | 318.533 |
| Bỏ vì dưới 2.000 ký tự | 312.033 (98,0%) |
| Bỏ vì trùng nội dung | 0 |
| Đạt ngưỡng, đã thu | 6.500 (2,0%), tổng 53,06 triệu ký tự |
| **Đưa vào ba tập** | **6.364** |

136 bài thu dư (do hệ số dư `--overshoot 1.02` để bù sai số khi chia) không được dùng.

## 2.4. Chia tập

Dữ liệu được chia **theo bài viết** sau khi xáo trộn với seed 0: mỗi bài thuộc đúng một tập, danh sách mã bài lưu trong `splits.json` và được kiểm tra trong `prepare.py`. Nhờ đó không có rò rỉ nội dung giữa tập huấn luyện và tập kiểm tra — điều quan trọng vì một mô hình ngôn ngữ có thể nhớ nguyên văn đoạn đã gặp.

**Bảng 2.3.** Ba tập dữ liệu (số ký tự tính cả ký tự `<doc>` mở đầu mỗi bài)

| Tập | Số ký tự | Số bài | Tỷ lệ `<unk>` |
|---|---|---|---|
| Huấn luyện (train) | 50.011.918 | 6.137 | 0,100% |
| Kiểm định (validation) | 1.000.567 | 120 | 0,058% |
| Kiểm tra (test) | 1.002.118 | 107 | 0,133% |

Ngoài ra, 1 triệu ký tự đầu tập huấn luyện được tách thành tập mẫu (`sample`) để thử code nhanh.

**Bảng 2.4.** Độ dài bài sau lọc (ký tự, không tính `<doc>`)

| Tập | Số bài | Trung bình | Trung vị | Phân vị 10% – 90% | Dài nhất |
|---|---|---|---|---|---|
| Huấn luyện | 6.137 | 8.148 | 4.468 | 2.300 – 15.758 | 197.107 |
| Kiểm định | 120 | 8.337 | 4.376 | 2.425 – 16.114 | 97.836 |
| Kiểm tra | 107 | 9.365 | 4.975 | 2.564 – 19.139 | 86.759 |

![Hình 2.2](../figures/length_hist_kept.png)

**Hình 2.2.** Phân bố độ dài bài sau lọc của ba tập.

Phân bố lệch phải mạnh: phần lớn bài dài 2.000–10.000 ký tự, đuôi dài tới gần 200.000 ký tự, và trung bình gần gấp đôi trung vị, nên độ dài điển hình được mô tả bằng trung vị (khoảng 4.500 ký tự). Ba tập có phân bố tương đương, tức chia ngẫu nhiên theo bài không tạo lệch. Đặt cạnh Hình 2.1 (bài sơ khai dồn quanh 140–190 ký tự), Hình 2.2 cho thấy tác dụng của ngưỡng 2.000 ký tự. Độ dài trung vị khoảng 4.500 ký tự cũng có nghĩa là phần lớn bài đủ dài để mô hình tận dụng ngữ cảnh 1.024 và 4.096 ký tự trong thí nghiệm theo L.

## 2.5. Từ vựng mức ký tự

**Vì sao mức ký tự.** Bàn phím phải gợi ý ngay cả khi người dùng mới gõ dở một từ (chức năng hoàn thành từ). Mô hình mức ký tự xử lý trường hợp này tự nhiên: phần đã gõ chỉ là các ký tự cuối của ngữ cảnh. Mô hình mức từ hoặc mức token con thì phải xử lý riêng từ gõ dở. Từ vựng ký tự nhỏ cũng giúp mô hình gọn, phù hợp với thiết bị.

**Xây từ vựng.** Tập huấn luyện có 5.932 ký tự khác nhau: chữ Latin, chữ Việt có dấu, cùng chữ Hán, Nhật, Hy Lạp, Cyrillic… xuất hiện rải rác trong tên riêng và trích dẫn. Nhóm giữ **273 ký tự phổ biến nhất**, phủ 99,90% số ký tự của tập huấn luyện, và thêm hai ký hiệu đặc biệt `<unk>` (mã 0, thay cho ký tự hiếm) và `<doc>` (mã 1, đánh dấu đầu bài), thành **275 ký tự**. Vì từ vựng lớn hơn 255 nên các file `.bin` lưu mã ký tự dạng số nguyên 16 bit.

Ký tự bị gộp vào `<unk>` đa số là ký tự ngoại ngữ trong tên riêng (ví dụ "Lý Trọng Tuấn (chữ Hán: 李<unk><unk>)"). Ngược lại, một số ký tự Hán, Nhật, Ả Rập, Cyrillic phổ biến trong tên riêng (王, 李, 皇, 大, 子, ン, ل…) vẫn lọt vào ngưỡng 99,9%. Tần suất trên tập huấn luyện phù hợp với tiếng Việt: khoảng trắng 20,4%, "n" 8,1%, "h" 5,9%, "t" 4,4%, "i" 4,3%, "c" 4,0% (các tổ hợp ng, nh, th, ch, tr), ký tự xuống dòng 0,64%.

**Cái giá của việc giữ chữ hoa.** Ngoài A–Z, từ vựng chỉ giữ được khoảng 17 chữ hoa tiếng Việt có dấu (Đ Ô Á Â Ấ Ở Ý Ủ Ú Ả Ư Í Ứ Ẩ É Ố Ê). Các chữ hoa có dấu hiếm hơn (Ạ, Ằ, Ộ, Ợ, Ừ…) thành `<unk>`, nên từ mở đầu bằng các chữ này không thể được gợi ý đúng.

Từ vựng thật lớn hơn nhiều so với khảo sát ban đầu (106 ký tự đủ phủ 99,9%) vì bài dài có nội dung đa dạng hơn bài sơ khai.

## 2.6. Dữ liệu cho đánh giá

**Tập mô phỏng gõ phím (`typing_sim.jsonl`).** Để đo độ chính xác gợi ý, `prepare.py` lấy 2.000 vị trí ngẫu nhiên trong tập kiểm tra: 1.000 vị trí cho chức năng (a) hoàn thành từ đang gõ (ví dụ đã gõ "Hoàn" → đáp án "Hoàng") và 1.000 vị trí cho chức năng (b) gợi ý từ tiếp theo (vừa gõ xong một từ, chưa gõ chữ nào của từ sau). Tại mỗi vị trí, tối đa 4.096 ký tự văn bản phía trước đóng vai "văn bản người dùng đã gõ"; độ dài trung vị đúng 4.096, tức gần như mọi vị trí có đủ ngữ cảnh tối đa. Từ thật đứng ngay sau là đáp án. Một phần đáp án là từ tiếng Anh hoặc tên nước ngoài lấy nguyên từ văn bản (ví dụ "drug", "Cathay").

**Đoạn mô phỏng gõ trọn (KSR).** Để đo tỷ lệ tiết kiệm phím gõ, bộ đánh giá lấy 50 đoạn khoảng 400 ký tự trong tập kiểm tra (seed 0, bắt đầu ở đầu từ, kết thúc ở ranh giới từ, không chứa `<doc>` hay `<unk>`, không chồng nhau), tổng 19.932 ký tự. Phần bài viết đứng trước mỗi đoạn được dùng làm ngữ cảnh.

**BPC trên toàn bộ tập kiểm tra.** Chỉ số chất lượng mô hình được tính trên toàn bộ 1.002.118 ký tự của tập kiểm tra. Chi tiết cách chấm cả ba loại ở `docs/eval_spec.md` và Chương 4.

Cả ba đều lấy từ tập kiểm tra, nên mô hình chưa từng thấy văn bản dùng để chấm.

## 2.7. Hạn chế của dữ liệu

1. **Văn phong.** Wikipedia là văn viết bách khoa, khác văn phong tin nhắn trên bàn phím điện thoại; kết quả gợi ý có thể khác khi dùng thật.
2. **Tập kiểm định và kiểm tra ít bài** (120 và 107 bài, mỗi bài trung bình 8–9 nghìn ký tự): chỉ số có thể chịu ảnh hưởng của chủ đề vài bài dài. Vì vậy nhóm chạy 3 seed tại L = 1.024 và kiểm định ghép cặp khi so sánh hai mô hình.
3. **Tỷ lệ `<unk>` trên tập kiểm tra (0,133%)** cao hơn tập kiểm định (0,058%), nhưng ảnh hưởng tới BPC rất nhỏ. Từ chứa ký tự `<unk>` không thể được gợi ý đúng.
4. **Tính đại diện.** Chỉ duyệt 318.533 bài (khoảng 25% bản dump) trước khi đủ dung lượng; bộ đệm trộn 10.000 bài không trộn đều toàn bộ dump, nên phân bố chủ đề có thể lệch theo các phần được đọc trước.
5. **Lỗi của bản dump gốc.** Khi Wikipedia bỏ template, một số bài mất chủ ngữ ở câu đầu (bắt đầu bằng "là một…") hoặc còn cặp ngoặc rỗng (ví dụ "Maximinus Thrax (; 173 – 238)"). Nhóm không sửa; tỷ lệ nhỏ.
6. **Chữ hoa có dấu hiếm thành `<unk>`** (mục 2.5), ảnh hưởng tới gợi ý từ mở đầu bằng các chữ này. Phân tích lỗi (mục 4.8) cho thấy khoảng 1/4 ca Top-1 sai có từ đúng viết hoa.
7. **Tập mô phỏng có từ không phải tiếng Việt** (mục 2.6): có thể báo thêm độ chính xác trên tập con chỉ gồm từ tiếng Việt.
8. Khảo sát ban đầu (mục 2.2) chỉ phản ánh 5.000 bài đầu luồng, phần lớn là bài sơ khai; phân bố độ dài của dữ liệu thật dùng Bảng 2.4 và Hình 2.2.
