# Dàn ý slide — Buổi báo cáo 2 (26/12/2026): Mamba vs Transformer cho bàn phím gợi ý từ tiếng Việt

30 phút trình bày + 15 phút Q&A · Template HUST · Chỉ trình bày thực nghiệm (lý thuyết Mamba đã xong ở buổi 1).
18 slide chính + 6 slide dự phòng. Khung slide draft: artifact "Mamba vs Transformer — Buổi báo cáo 2 (draft)".
Số liệu khóa ở tag `results-v1.1` (Q21); mọi hình lấy từ `figures/` (sinh bởi `notebooks/figures.ipynb`), không nhập số tay.

Nguyên tắc cho mọi slide kết quả:
- Tiêu đề slide là **kết luận**, không phải tên biểu đồ.
- Ghi rõ GPU/CPU, số seed; ở L = 1.024 báo trung bình qua 3 seed.
- Mỗi người trình bày đúng phần mình đã làm và viết trong báo cáo (thầy chấm đóng góp từng người).

## Slide chính — ý chính và người trình bày

| # | Tiêu đề (kết luận) | Người trình bày | 3 ý chính | Hình/bảng | Phút |
|---|---|---|---|---|---|
| 1 | Mamba cho bàn phím gợi ý từ tiếng Việt — so sánh với Transformer | Ngọc Hà | Tên đề tài, nhóm, môn học; buổi 2 chỉ trình bày thực nghiệm | — | 0,5 |
| 2 | Mamba giữ trạng thái cố định, Transformer giữ toàn bộ văn bản đã đọc | Ngọc Hà | Nhắc lại buổi 1 trong 1 slide: Transformer nhìn lại mọi ký tự qua KV cache (tăng theo văn bản); Mamba nén vào trạng thái cố định, chi phí mỗi ký tự không đổi; câu hỏi: ở quy mô điện thoại, đổi kiến trúc thì được gì, mất gì | Sơ đồ KV cache vs trạng thái | 1,5 |
| 3 | Bàn phím cần gợi ý chính xác và phản hồi tức thì trên máy | Ngọc Hà | 2 chức năng: hoàn thành từ đang gõ, gợi ý từ tiếp theo (Bảng 1.1); mô hình ngôn ngữ mức ký tự + beam search tới hết từ; Câu hỏi 1 độ chính xác, Câu hỏi 2 chi phí huấn luyện, Câu hỏi 3 chạy trên thiết bị | Bảng 1.1 | 1,5 |
| 4 | 50 triệu ký tự Wikipedia tiếng Việt, chia theo bài để không rò rỉ | Thu Hằng | Lọc bài < 2.000 ký tự (bài sơ khai do bot), NFC, giữ chữ hoa; train/val/test 50M/1M/1M ký tự, chia theo bài; từ vựng 275 ký tự phủ 99,9% | Bảng 2.3, hình độ dài bài | 1,5 |
| 5 | Đánh giá như một người đang gõ phím thật | Thanh Hằng | 2.000 vị trí mô phỏng gõ phím trong tập test (1.000 mỗi chức năng); Top-1/Top-3, KSR = tỷ lệ phím tiết kiệm khi chạm chọn gợi ý; BPC test + kiểm định ghép cặp | Bảng 4.3 | 1,5 |
| 6 | Hai mô hình cùng 7,2 triệu tham số, chỉ khác phần lõi | Tiến Dũng (Mamba) + Duyên Hà (Transformer) | Mamba 8 block × d 368 (mamba-ssm, tự build trên Kaggle); Transformer 4 layer × d 384, RoPE; lệch tham số 0,18%; dùng chung embedding, lớp đầu ra, vòng huấn luyện, hàm gợi ý | Bảng 3.5 | 2 |
| 7 | So sánh công bằng: cùng dữ liệu, cùng ngân sách, cùng phần cứng | Duyên Hà | 200 triệu ký tự mỗi lượt, 32.768 ký tự/bước, AdamW + cosine, fp16, T4; L = 256/1.024/4.096, 3 seed ở 1.024; 12 lượt, 8,5 giờ GPU | Bảng 4.2 | 1,5 |
| 8 | Gợi ý từng phím: cập nhật trạng thái 1 ký tự rồi beam search tới hết từ | Tiến Dũng | `step` cập nhật trạng thái theo ký tự mới, không chạy lại cả văn bản; beam 5, tối đa 10 ký tự, điểm có xác suất kết thúc từ; kiểm chứng: sinh từng bước khớp chạy cả chuỗi, beam search khớp vét cạn | Sơ đồ suggest | 1,5 |
| 9 | Câu hỏi 1: ngang nhau ở ngữ cảnh ngắn, Transformer chính xác hơn từ L = 1.024 | Thanh Hằng | L = 256: BPC, Top-3 tương đương; L ≥ 1.024: Transformer BPC thấp hơn 0,05–0,07 bit, Top-3 +1,5 điểm, KSR +2 điểm; Mamba gần như không hưởng lợi khi L tăng | Hình 7 | 2 |
| 10 | Khác biệt ổn định qua 3 seed và có ý nghĩa thống kê | Thanh Hằng | Δ cùng dấu ở cả 3 seed, lớn hơn dao động giữa seed; BPC, KSR p < 0,001 ở cả 4 cặp; với người dùng: khoảng 2 phím trên 100 phím gõ | Bảng 4.6 | 1 |
| 11 | Câu hỏi 2: Mamba chỉ huấn luyện nhanh hơn khi chuỗi từ khoảng 4.096 ký tự | Thanh Hằng | Mamba 66–84 nghìn ký tự/s gần như không đổi; Transformer 138 → 34 nghìn; giao nhau ở L ≈ 4.096, gấp 2,45 lần ở 16.384; bộ nhớ như nhau ≈ 2,7 GB | Hình 3 | 2 |
| 12 | Câu hỏi 3: trên CPU, Mamba phản hồi mỗi phím như nhau dù văn bản dài bao nhiêu | Tiến Dũng | CPU 1 luồng: Mamba 43–50 ms, Transformer 96 ms → 2,3 s; trên GPU T4 cả hai phẳng (chi phí khởi chạy kernel) nên đo thêm CPU; chênh lệch chủ yếu ở beam search chép KV cache | Hình 4 CPU, Bảng 5b | 2 |
| 13 | Bộ nhớ khi gõ: Mamba 0,45 MB cố định, KV cache Transformer tăng tuyến tính | Tiến Dũng | Trạng thái Mamba = KV cache của 38 ký tự; Transformer 96 MB ở 8.192 ký tự (fp32); mô hình 27,5 MB fp32 | Hình 4 (phải) | 1 |
| 14 | Transformer không dùng được ngữ cảnh dài hơn lúc huấn luyện, Mamba thì được | Duyên Hà | Vượt L: Top-3 Transformer 60% → 16% (8% ở 16×), Mamba giữ ~59%; RoPE gặp vị trí chưa học; hệ quả: trên máy Transformer phải cắt ngữ cảnh → chậm hơn Mamba 5,7 lần ở 1.024 ký tự | Hình 5 | 2 |
| 15 | Vì sao Transformer chính xác hơn: nó chép lại được chuỗi lặp | Thu Hằng | Δ BPC tương quan với mức lặp copy8 (r ≈ −0,43); 10% đoạn lặp nhiều nhất: Transformer hơn 0,12–0,17 bit; lỗi dấu, hoa thường < 1,5% ca sai, ~1/4 ca sai là tên riêng | Hình 6, Bảng 4.12 | 2 |
| 16 | Huấn luyện gấp đôi không thu hẹp khoảng cách — Mamba không phải "chưa học đủ" | Ngọc Hà | 400M ký tự: BPC Mamba giảm 0,033, Transformer 0,059 bit; quy tắc kết luận đặt trước khi có số; Mamba bắt đầu khớp quá mức (val tăng lại) | Bảng 8 | 1,5 |
| 17 | Demo: bàn phím chạy hai mô hình song song trên CPU | Ngọc Hà | Video 46 giây (`demo/demo_mamba_transformer_45s.mp4`, laptop, CPU 1 luồng): câu ngắn cả hai dưới 100 ms (Mamba 62, Transformer 29 ms); dán đoạn ~4.000 ký tự → Transformer ~381 ms/phím, Mamba ~61 ms, chậm hơn ≈ 6× (Bảng 4.14, Q20; lần dán Mamba mất 3,7 s); gợi ý khớp hàm chấm điểm | Video | 2 |
| 18 | Kết luận: đánh đổi chính xác – hiệu quả; Mamba hợp hơn cho bàn phím trên máy | Ngọc Hà | Transformer chính xác hơn ~1,5 điểm Top-3 trong độ dài đã học; Mamba nhanh, bộ nhớ cố định, ổn định với văn bản dài; hạn chế: Wikipedia, quy mô nhỏ, CPU Kaggle; hướng mở: dữ liệu hội thoại, mô hình lai, đo trên điện thoại | — | 1,5 |
| | **Tổng** | | | | **≈ 29** |

## Slide dự phòng (Q&A)

| # | Nội dung | Người |
|---|---|---|
| D1 | Siêu tham số đầy đủ hai mô hình và phân bổ tham số (Bảng 3.1, 3.3) | Tiến Dũng, Duyên Hà |
| D2 | Kết quả từng lượt, từng seed (Bảng 3 đầy đủ, `rq1_suggest_table.md`) | Thanh Hằng |
| D3 | Cài đặt và kiểm chứng Mamba: build mamba-ssm, kernel khớp tham chiếu 6,5·10⁻⁵, backend torch | Tiến Dũng |
| D4 | Cách tính Top-k, KSR, kiểm định ghép cặp (eval_spec) | Thanh Hằng |
| D5 | Phân tích lỗi chi tiết (Bảng 4.12) và ví dụ | Thu Hằng |
| D6 | Đường val BPC theo bước, giờ GPU từng lượt (Hình 1, Bảng 1) | Duyên Hà |

## Mốc
| Mốc | Hạn |
|---|---|
| Góp ý khung slide draft; Ngọc Hà chuyển sang template HUST | 06/12 |
| Slide bản 1 đủ hình và số (sau tag `results-v1.1`) | 09/12 |
| Tập dượt lần 1 (bấm giờ, cả nhóm hỏi vặn) | 14/12 |
| Tập dượt lần 2, chốt slide dự phòng — hoàn thành toàn bộ trước 17/12 | 16/12 |

## Chuẩn bị Q&A — câu trả lời nháp (mỗi người chỉnh câu của mình, ≤ 5 dòng; ai cũng phải hiểu toàn pipeline)

| Câu hỏi dự kiến | Người | Câu trả lời nháp |
|---|---|---|
| So sánh có công bằng không? | Duyên Hà | Cùng số tham số (lệch 0,18%), cùng dữ liệu và cách chia, cùng 200 triệu ký tự huấn luyện, cùng số ký tự mỗi bước ở mọi L, cùng optimizer và lịch learning rate, cùng T4 và fp16, cùng hàm gợi ý (beam 5). Hai mô hình dùng chung embedding, lớp đầu ra, vòng huấn luyện; chỉ khác phần lõi. Kết luận dựa trên kiểm định ghép cặp và 3 seed. |
| Đã cài Mamba thế nào, kiểm chứng ra sao? Backend torch có làm sai số đo tốc độ không? | Tiến Dũng | Dùng `mamba-ssm` 2.3.2 với kernel CUDA, nhóm tự build cho torch 2.11/CUDA 13 trên Kaggle. Kernel khớp hàm tham chiếu (lệch 6,5·10⁻⁵); mô hình khớp bản PyTorch thuần; sinh từng bước khớp chạy cả chuỗi. Mọi số đo tốc độ trên GPU dùng kernel CUDA; backend torch chỉ dùng trên CPU (Câu hỏi 3 CPU, demo), nơi kernel CUDA không chạy được. |
| Vì sao mức ký tự, vì sao giữ chữ hoa? | Thu Hằng | Mức ký tự gợi ý được cả khi từ đang gõ dở (chức năng a) và có từ vựng nhỏ (275 ký tự), hợp với thiết bị. Giữ chữ hoa vì bàn phím phải gợi ý đúng tên riêng và chữ đầu câu; cái giá là một số chữ hoa có dấu hiếm thành `<unk>`. |
| Tập mô phỏng gõ phím tạo thế nào, có rò rỉ không? | Thu Hằng | 2.000 vị trí lấy ngẫu nhiên trong tập test (1.000 mỗi chức năng); văn bản trước vị trí là "đã gõ", từ thật phía sau là đáp án. Tập chia theo bài viết nên không bài nào vừa ở train vừa ở test. Chọn checkpoint theo val, test chỉ chấm một lần. |
| KSR tính thế nào, có phản ánh trải nghiệm thật không? | Thanh Hằng | Gõ lại 50 đoạn test từng ký tự; khi từ đúng có trong 3 gợi ý thì chạm chọn (1 phím). KSR = số phím tiết kiệm / tổng số ký tự. Đây là cận trên: giả định người dùng luôn nhìn gợi ý và chọn ngay khi đúng; không tính thời gian đọc gợi ý hay bộ gõ Telex. |
| Kết quả có ổn định qua các seed không? | Thanh Hằng | Ở L = 1.024 có 3 seed: độ lệch chuẩn BPC 0,003 (Mamba), 0,013 (Transformer), nhỏ hơn nhiều khoảng cách 0,05–0,07 bit; Δ cùng dấu ở cả 3 seed. Các cấu hình khác 1 seed — đó là hạn chế. |
| Nếu Transformer chính xác hơn thì kết luận gì? | Ngọc Hà | Đó là một đánh đổi: Transformer hơn khoảng 2 phím trên 100 phím gõ, nhưng trên CPU chậm hơn Mamba 2–50 lần tùy độ dài văn bản và không dùng được ngữ cảnh dài hơn lúc huấn luyện. Với bàn phím chạy trên máy, nhóm chọn Mamba; nếu chạy trên server với ngữ cảnh ngắn thì Transformer hợp hơn. |
| Có chạy được trên điện thoại không? | Thanh Hằng + Tiến Dũng | Mô hình 27,5 MB (fp32), 13,7 MB (fp16); trạng thái Mamba 0,45 MB. Trên CPU 1 luồng Mamba ~44 ms/phím, dưới ngưỡng ~100 ms. Nhóm chưa đo trên điện thoại thật; cần xuất mô hình và lượng tử hóa (hướng phát triển). |
| Vì sao trên GPU Mamba không nhanh hơn khi gợi ý, còn CPU thì có? | Tiến Dũng | Với mô hình 7,2 triệu tham số và batch 1, GPU gần như rảnh; thời gian bị chi phối bởi chi phí khởi chạy kernel, và Mamba gọi nhiều kernel nhỏ hơn. Trên CPU, thời gian tỷ lệ với lượng tính toán thật: Transformer phải nhìn lại toàn bộ KV cache nên chậm dần, Mamba không. |
| RoPE sao không ngoại suy được? Có cách khắc phục không? | Duyên Hà | RoPE mã hóa vị trí bằng góc quay; mô hình chỉ học các khoảng cách tới L, vượt L gặp góc chưa từng thấy nên attention phân bố sai. Có các kỹ thuật mở rộng (nội suy vị trí, NTK, YaRN) hoặc cửa sổ trượt; nhóm không áp dụng vì nằm ngoài phạm vi so sánh, nên trên máy Transformer phải cắt ngữ cảnh. |
| Vì sao Mamba không tận dụng được ngữ cảnh dài? | Thu Hằng | Mamba nén cả ngữ cảnh vào trạng thái cố định (8 × 736 × 16 số), không nhớ chính xác được mọi chuỗi đã gặp; attention thì truy cập trực tiếp. Phân tích từng đoạn cho thấy đoạn càng nhiều chuỗi lặp (copy8), Transformer càng thắng (r ≈ −0,43) — đúng sự đánh đổi bài báo Mamba nêu ở mục 3.1. |
| Transformer thắng có phải vì Mamba chưa học đủ? | Ngọc Hà | Nhóm kiểm tra bằng cách huấn luyện gấp đôi (400M ký tự) và đặt quy tắc kết luận trước khi có số. Mamba giảm 0,033 bit, Transformer giảm 0,059 bit: khoảng cách lớn hơn chứ không nhỏ đi; Mamba còn bắt đầu khớp quá mức. Vậy không phải do Mamba chưa học đủ. |
| Vì sao không thử Selective Copying / Induction Heads như bài báo? | Ngọc Hà | Thầy yêu cầu một bài toán ứng dụng; nhóm chọn bàn phím. Thay vào đó, phân tích copy8 và ngoại suy trên dữ liệu thật đo đúng hai khả năng mà hai tác vụ đó kiểm tra: chép chuỗi từ ngữ cảnh và ngoại suy độ dài. |
| Kết quả có áp dụng cho mô hình lớn không? | Duyên Hà | Không chắc: bài báo cho thấy Mamba theo kịp Transformer ở 125M–1,3B tham số. Kết luận về hiệu quả (tuyến tính, trạng thái cố định) không phụ thuộc quy mô; kết luận về độ chính xác thì chỉ đúng ở quy mô nhỏ của nhóm. |
