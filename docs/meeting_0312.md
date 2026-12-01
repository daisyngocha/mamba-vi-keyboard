# Họp review tuần 2 – chốt tuần 3 (03/12/2026 · ≈ 60 phút)

Chủ trì: TN (Lê Thị Ngọc Hà). Tài liệu đi kèm: `docs/results_week2.md` (mục 7: kết quả mới 30/11), `docs/decisions.md`
(Q15–Q18), `docs/report/README.md` (phân công viết), issue #63, Google Sheet *Theo dõi lượt chạy & đóng góp*.

**Chuẩn bị trước họp (mỗi người, ≈ 30 phút):**
1. Đọc `docs/results_week2.md` mục 7 và xem 3 hình mới trong `figures/`: `fig4_latency_vs_T_cpu1t.png`,
   `fig5_extrapolation.png`, `fig6_delta_bpc_by_copy8.png`.
2. Đọc mục báo cáo đứng tên mình trong `docs/report/` (bảng ở `README.md`) và phần mình được giao giải thích chéo (mục 4).
3. Điền giờ làm tuần 2 vào tab *Nhật ký đóng góp*.

## Chương trình

| # | Nội dung | Phút | Người dẫn |
|---|---|---|---|
| 1 | Tình trạng: tuần 2 đóng, việc tuần 3 đã làm sớm | 5 | TN |
| 2 | Ba kết quả mới (CPU, ngoại suy, copy8) và thông điệp chính | 10 | TN |
| 3 | Quyết định đã chốt Q15–Q18; lượt 400M đang chạy | 5 | TN |
| 4 | Giải thích chéo kết quả | 15 | Cả nhóm |
| 5 | Phân công viết báo cáo, slide, Q&A | 10 | TN |
| 6 | Demo trực tiếp | 5 | TN |
| 7 | Mốc tiếp theo, nhật ký đóng góp, biên bản | 10 | TN |

## 1. Tình trạng

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| 10 lượt huấn luyện 200M ký tự | Xong, 10/10 đạt kiểm tra sức khỏe, 6,16 giờ GPU | `figures/runs_summary.md` |
| RQ1: BPC test, Top-k, KSR, lỗi, kiểm định ghép cặp | Xong cả 10 lượt | Bảng 3, 4 `figures.ipynb`; PR #57, #59 |
| RQ2: bench theo L + giờ GPU thực tế | Xong | Bảng 2, Hình 3 |
| RQ3 trên T4 và CPU 1 luồng (cặp L1024 s0) | Xong | Bảng 5, 5b, Hình 4; PR #65, #66, #69 |
| Ngoại suy độ dài `l_ctx` 2.048 / 4.096 | Xong | Bảng 6, Hình 5; PR #67 |
| Cửa sổ khó (copy8) | Xong | Bảng 7, Hình 6; PR #68 |
| Demo bàn phím (2 mô hình, CPU, giữ ngữ cảnh khi gõ) | Xong, chờ video | PR #69, #72 |
| Độ nhạy ngân sách 2 lượt L256 × 400M (Q16) | **Đang chạy** (Ngọc Hà) | Bảng 8 tự cập nhật khi có log |
| Nháp báo cáo | Chương 1, 3.2–3.7, 4.1–4.2, 4.5, 4.6.2–4.6.3, 4.8, 4.9 | `docs/report/`; PR #73 |

## 2. Ba kết quả mới (`results_week2.md` mục 7)

1. **RQ3 trên CPU:** Mamba 43–50 ms mỗi phím ở mọi độ dài văn bản; Transformer tăng từ 96 ms (T = 256) lên 249 ms
   (T = 1.024) và 2.286 ms (T = 8.192). Trên T4 cả hai phẳng vì giới hạn ở chi phí khởi chạy kernel.
2. **Ngoại suy:** Transformer vượt L lúc huấn luyện thì hỏng (Top-3 60% → 16%), Mamba giữ nguyên. Hệ quả: trên thiết bị
   Transformer phải cắt ngữ cảnh về L.
3. **copy8:** đoạn văn càng nhiều chuỗi lặp, Transformer càng thắng (r ≈ −0,43); giải thích vì sao Mamba không tận dụng
   được ngữ cảnh dài.

**Thông điệp chính (Q18):** Transformer chính xác hơn trong phạm vi độ dài đã huấn luyện nhờ chép chuỗi lặp từ ngữ cảnh;
Mamba ổn định khi văn bản vượt độ dài huấn luyện, độ trễ và bộ nhớ không đổi → phù hợp hơn cho bàn phím trên thiết bị,
đổi lại Top-3 thấp hơn khoảng 1–1,5 điểm. Có thể điều chỉnh theo kết quả 400M.

## 3. Quyết định đã chốt 01/12 (`docs/decisions.md`)

| # | Nội dung | Ý kiến tại họp |
|---|---|---|
| Q15 | Demo dùng `mamba_L1024_s2`, `transformer_L1024_s1` (val BPC tốt nhất ở L = 1.024); video do Ngọc Hà làm | |
| Q16 | 2 lượt L256 s0 × 400M ký tự; quy tắc kết luận đặt trước: Mamba giảm BPC nhiều hơn Transformer ≥ 0,02 bit → Mamba chưa học đủ. Lưu ý: 400M ≈ 8 lượt qua cùng dữ liệu, đo tác động của huấn luyện lâu hơn chứ không phải thêm dữ liệu | |
| Q17 | Tag `results-v1` (khóa số liệu) sau khi chấm xong 2 lượt Q16, hạn 09/12 | |
| Q18 | Thông điệp chính như mục 2 | |

## 4. Giải thích chéo (2–3 phút mỗi người, kèm 1 câu hỏi vặn)

Mỗi người giải thích một kết quả **không phải phần mình viết**, bằng lời của mình.

| Người trình bày | Giải thích | Câu hỏi vặn gợi ý |
|---|---|---|
| Thu Hằng | RQ3 trên CPU (Hình 4 cpu1t, Bảng 5b) | Vì sao trên T4 hai đường phẳng mà trên CPU thì không? |
| Tiến Dũng | Ngoại suy (Hình 5) | Vì sao RoPE không ngoại suy được, còn Mamba thì được? |
| Duyên Hà | copy8 (Hình 6) | Vì sao trạng thái cố định khó chép lại chuỗi đã gặp xa? |
| Thanh Hằng | Phân tích lỗi (Bảng 4) | Vì sao gần như không có lỗi dấu thanh? |
| Ngọc Hà | Demo: giữ ngữ cảnh khi gõ Telex (`demo/live.py`) | Vì sao Transformer trong demo chậm khi văn bản dài hơn 1.024 ký tự? |

## 5. Phân công viết báo cáo, slide, Q&A

**Báo cáo** (`docs/report/README.md`; mỗi người chỉ sửa mục của mình trong `ch4_thuc_nghiem.md`):

| Người | Viết | Review | Hạn |
|---|---|---|---|
| Thanh Hằng | 4.3 RQ1, 4.4 RQ2, 4.6.1 (đoạn cuối 4.3 chờ 400M) | 3.6–3.7, 4.1–4.2, 4.9 | 07/12 (4.3: 09/12) |
| Tiến Dũng | — | 4.5 RQ3, 3.4 Mamba, 4.8 | 05/12 |
| Duyên Hà | — | 4.6.2 ngoại suy, 3.3 Transformer, 4.5 | 05/12 |
| Thu Hằng | — | 4.6.3 copy8, 4.8 lỗi, 3.2 Dữ liệu | 05/12 |
| Ngọc Hà | 4.6.4 (400M), 4.10, Chương 5, 3.1 | Chương 1, 3.5 | 09/12 |

Review = đọc kỹ, đối chiếu số với `figures/`, sửa thẳng vào file qua PR; ai review mục nào thì phải trả lời được câu hỏi
của thầy về mục đó.

**Slide** (`docs/slides_outline.md`): mỗi người gửi Ngọc Hà 3 ý chính cho slide của mình trước **05/12**; khung slide có
hình thật **06/12**.

**Q&A:** mỗi người soạn câu trả lời ≤ 5 dòng cho câu hỏi của mình trong `docs/slides_outline.md` (bảng *Chuẩn bị Q&A*,
đã thêm 4 câu cho kết quả mới), hạn **09/12**.

## 6. Demo trực tiếp

Ngọc Hà chạy `python -m demo.app`: gõ câu ngắn, sửa bằng Telex, rồi dán đoạn ~4.000 ký tự và gõ tiếp để thấy ms của
Transformer tăng còn Mamba giữ nguyên. Góp ý cho kịch bản video 30–45 giây.

## 7. Mốc tiếp theo

| Ngày | Mốc |
|---|---|
| 05/12 | Review xong các mục nháp; 3 ý chính cho slide gửi Ngọc Hà |
| 06/12 | Khung slide có hình thật |
| 07/12 | Nháp 4.4, 4.6.1 |
| 08/12 | Chấm xong 2 lượt 400M, Bảng 8 + mục 4.6.4 |
| 09/12 | Nháp 4.3, 4.10, Chương 5; câu trả lời Q&A; tag `results-v1` |
| 10/12 | Họp cuối tuần 3: kiểm tra checklist, hỏi vặn chéo, giao việc tuần 4 (ghép Word, Readme.txt, tập dượt) |

## 8. Biên bản (điền tại họp)

- Có mặt: ☐ Ngọc Hà ☐ Thu Hằng ☐ Tiến Dũng ☐ Duyên Hà ☐ Thanh Hằng
- Ý kiến về Q15–Q18 (thay đổi nếu có):
- Thông điệp chính chốt:
- Phân công thay đổi so với mục 5:
- Vướng mắc và người xử lý:
