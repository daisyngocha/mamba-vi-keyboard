# Họp review tuần 2 – chốt tuần 3 (03/12/2026 · ≈ 60 phút)

Chủ trì: TN (Lê Thị Ngọc Hà). Tài liệu đi kèm: `docs/results_week2.md` (mục 7: kết quả mới 30/11; mục 8: kết quả 400M),
`docs/decisions.md` (Q15–Q19), `docs/report/README.md` (phân công viết), issue #63, Google Sheet *Theo dõi lượt chạy & đóng góp*.

**Chuẩn bị trước họp (mỗi người, ≈ 30 phút):**
1. Đọc `docs/results_week2.md` mục 7–8 và xem các hình mới trong `figures/`: `fig4_latency_vs_T_cpu1t.png`,
   `fig5_extrapolation.png`, `fig6_delta_bpc_by_copy8.png`, `fig7_rq1_test_by_L.png`.
2. Đọc mục báo cáo đứng tên mình trong `docs/report/` (bảng ở `README.md`), ý chính slide và câu trả lời Q&A nháp của
   mình trong `docs/slides_outline.md`, và phần mình được giao giải thích chéo (mục 4).
3. Điền giờ làm tuần 2 vào tab *Nhật ký đóng góp*.

## Chương trình

| # | Nội dung | Phút | Người dẫn |
|---|---|---|---|
| 1 | Tình trạng: tuần 2 đóng, việc tuần 3 đã làm sớm | 5 | TN |
| 2 | Bốn kết quả mới (CPU, ngoại suy, copy8, 400M) và thông điệp chính | 10 | TN |
| 3 | Quyết định đã chốt Q15–Q21; khóa số liệu `results-v1`, `results-v1.1` | 5 | TN |
| 4 | Giải thích chéo kết quả | 15 | Cả nhóm |
| 5 | Bản nháp báo cáo, khung slide, Q&A: mỗi người nhận phần của mình | 10 | TN |
| 6 | Demo trực tiếp | 5 | TN |
| 7 | Mốc tiếp theo, nhật ký đóng góp, biên bản | 10 | TN |

## 1. Tình trạng

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| 10 lượt huấn luyện 200M ký tự | Xong, 10/10 đạt kiểm tra sức khỏe, 6,16 giờ GPU | `figures/runs_summary.md` |
| Câu hỏi 1: BPC test, Top-k, KSR, lỗi, kiểm định ghép cặp | Xong cả 10 lượt | Bảng 3, 4 `figures.ipynb`; PR #57, #59 |
| Câu hỏi 2: bench theo L + giờ GPU thực tế | Xong | Bảng 2, Hình 3 |
| Câu hỏi 3 trên T4 và CPU 1 luồng (cặp L1024 s0) | Xong | Bảng 5, 5b, Hình 4; PR #65, #66, #69 |
| Ngoại suy độ dài `l_ctx` 2.048 / 4.096 | Xong | Bảng 6, Hình 5; PR #67 |
| Cửa sổ khó (copy8) | Xong | Bảng 7, Hình 6; PR #68 |
| Demo bàn phím (2 mô hình, CPU, giữ ngữ cảnh khi gõ) | Xong; video 46 giây, số đo theo video (Q20) | PR #69, #72, #79; `demo/demo_mamba_transformer_45s.mp4` |
| Độ nhạy ngân sách 2 lượt L256 × 400M (Q16) | Xong — Q19 | Bảng 8, Hình 5; PR #75, #76 |
| Khóa số liệu (Q17, Q21) | Tag `results-v1` trên commit `9b4002f`; `results-v1.1` trên commit `67d52f6` (thêm Hình 7, số demo theo video) | `docs/decisions.md` Q17, Q21 |
| Nháp báo cáo | Đủ mọi mục (Chương 1, 3.1–3.7, 4.1–4.10, Chương 5), Ngọc Hà đang review | `docs/report/`; PR #73, #76, #77 |
| Slide, Q&A | Khung slide draft; ý chính từng slide theo người; câu trả lời Q&A nháp | Artifact khung slide; `docs/slides_outline.md`; PR #77 |

## 2. Ba kết quả mới (`results_week2.md` mục 7)

1. **Câu hỏi 3 trên CPU:** Mamba 43–50 ms mỗi phím ở mọi độ dài văn bản; Transformer tăng từ 96 ms (T = 256) lên 249 ms
   (T = 1.024) và 2.286 ms (T = 8.192). Trên T4 cả hai phẳng vì giới hạn ở chi phí khởi chạy kernel.
2. **Ngoại suy:** Transformer vượt L lúc huấn luyện thì hỏng (Top-3 60% → 16%), Mamba giữ nguyên. Hệ quả: trên thiết bị
   Transformer phải cắt ngữ cảnh về L.
3. **copy8:** đoạn văn càng nhiều chuỗi lặp, Transformer càng thắng (r ≈ −0,43); giải thích vì sao Mamba không tận dụng
   được ngữ cảnh dài.
4. **400M (Q16, Q19):** huấn luyện gấp đôi, BPC test Mamba giảm 0,033, Transformer giảm 0,059 bit; khoảng cách nới rộng
   về phía Transformer, Mamba bắt đầu khớp quá mức → Transformer thắng không phải vì Mamba chưa học đủ.

**Thông điệp chính (Q18):** Transformer chính xác hơn trong phạm vi độ dài đã huấn luyện nhờ chép chuỗi lặp từ ngữ cảnh;
Mamba ổn định khi văn bản vượt độ dài huấn luyện, độ trễ và bộ nhớ không đổi → phù hợp hơn cho bàn phím trên thiết bị,
đổi lại Top-3 thấp hơn khoảng 1–1,5 điểm. Kết quả 400M không làm đổi thông điệp (Q19).

## 3. Quyết định đã chốt 01/12 (`docs/decisions.md`)

| # | Nội dung | Ý kiến tại họp |
|---|---|---|
| Q15 | Demo dùng `mamba_L1024_s2`, `transformer_L1024_s1` (val BPC tốt nhất ở L = 1.024); video do Ngọc Hà làm | |
| Q16 | 2 lượt L256 s0 × 400M ký tự; quy tắc kết luận đặt trước: Mamba giảm BPC nhiều hơn Transformer ≥ 0,02 bit → Mamba chưa học đủ. Lưu ý: 400M ≈ 8 lượt qua cùng dữ liệu, đo tác động của huấn luyện lâu hơn chứ không phải thêm dữ liệu | |
| Q17 | Tag `results-v1` (khóa số liệu) sau khi chấm xong 2 lượt Q16, hạn 09/12 | |
| Q18 | Thông điệp chính như mục 2 | |
| Q19 | Kết quả 400M: Mamba không hưởng lợi hơn từ huấn luyện lâu hơn; giữ Q18. Quy tắc Q16 thêm nhánh "Transformer lợi hơn" khi có số (nêu rõ trong báo cáo) | |

## 4. Giải thích chéo (2–3 phút mỗi người, kèm 1 câu hỏi vặn)

Mỗi người giải thích một kết quả **không phải phần mình viết**, bằng lời của mình.

| Người trình bày | Giải thích | Câu hỏi vặn gợi ý |
|---|---|---|
| Thu Hằng | Câu hỏi 3 trên CPU (Hình 4 cpu1t, Bảng 5b) | Vì sao trên T4 hai đường phẳng mà trên CPU thì không? |
| Tiến Dũng | Ngoại suy (Hình 5) | Vì sao RoPE không ngoại suy được, còn Mamba thì được? |
| Duyên Hà | copy8 (Hình 6) | Vì sao trạng thái cố định khó chép lại chuỗi đã gặp xa? |
| Thanh Hằng | Phân tích lỗi (Bảng 4) | Vì sao gần như không có lỗi dấu thanh? |
| Thu Hằng (thêm nếu còn giờ) | Kết quả 400M (Bảng 8) | Vì sao val của Mamba tăng lại mà Transformer thì không? |
| Ngọc Hà | Demo: giữ ngữ cảnh khi gõ Telex (`demo/live.py`) | Vì sao Transformer trong demo chậm khi văn bản dài hơn 1.024 ký tự? |

## 5. Báo cáo, slide, Q&A: mỗi người nhận phần của mình

Bản nháp mọi mục báo cáo, khung slide và câu trả lời Q&A đã có; Ngọc Hà review bản nháp báo cáo. Việc của mỗi thành
viên từ nay là **nắm và chỉnh lại phần đứng tên mình** — đọc kỹ, đối chiếu số với `figures/`, sửa thẳng qua PR, và
trình bày, trả lời được câu hỏi về phần đó.

| Người | Mục báo cáo | Slide trình bày | Câu Q&A | Hạn chỉnh sửa |
|---|---|---|---|---|
| Ngọc Hà | Chương 1, 3.1, 3.5, 4.1–4.2, 4.6.4, 4.10, Chương 5 | Mở đầu, câu hỏi–thiết kế, kết luận | Kết luận khi Transformer chính xác hơn; Mamba chưa học đủ? | 07/12 |
| Thu Hằng | 3.2 Dữ liệu, 4.6.3 copy8, 4.8 Phân tích lỗi | Dữ liệu; copy8 + lỗi | Mức ký tự, chữ hoa; tập mô phỏng; copy8 | 07/12 |
| Tiến Dũng | 3.4 Mamba, 4.5 Câu hỏi 3 | Hai mô hình (phần Mamba); Câu hỏi 3 | Cài Mamba, backend; GPU vs CPU | 07/12 |
| Duyên Hà | 3.3 Transformer, 4.6.2 Ngoại suy | Hai mô hình (phần Transformer); ngoại suy | So sánh công bằng; RoPE | 07/12 |
| Thanh Hằng | 3.6–3.7 Gợi ý, demo; 4.3 Câu hỏi 1; 4.4 Câu hỏi 2; 4.6.1; 4.9 | Câu hỏi 1, Câu hỏi 2, demo | KSR; ổn định seed; điện thoại | 07/12 |

**Slide:** ý chính từng slide và người trình bày ở `docs/slides_outline.md`; khung slide draft (artifact, link trong
nhóm chat). Mỗi người góp ý slide của mình trước **06/12**.

**Q&A:** câu trả lời nháp ở `docs/slides_outline.md`; mỗi người chỉnh câu của mình, hạn **09/12**.

## 6. Demo trực tiếp

Ngọc Hà chạy `python -m demo.app`: gõ câu ngắn, sửa bằng Telex, rồi dán đoạn ~4.000 ký tự và gõ tiếp để thấy ms của
Transformer tăng còn Mamba giữ nguyên. Góp ý cho kịch bản video 30–45 giây.

## 7. Mốc tiếp theo

| Ngày | Mốc |
|---|---|
| 06/12 | Góp ý khung slide; Ngọc Hà chèn template HUST |
| 07/12 | Mỗi người chỉnh xong mục báo cáo đứng tên mình (PR) |
| 08/12 | Video demo 30–45 giây (Ngọc Hà) |
| 09/12 | Chỉnh xong câu trả lời Q&A; slide bản 1 đủ hình và số |
| 10/12 | Họp cuối tuần 3: kiểm tra checklist, hỏi vặn chéo, giao việc tuần 4 (ghép Word, Readme.txt, tập dượt 14/12 và 16/12) |

## 8. Biên bản (điền tại họp)

- Có mặt: ☐ Ngọc Hà ☐ Thu Hằng ☐ Tiến Dũng ☐ Duyên Hà ☐ Thanh Hằng
- Ý kiến về Q15–Q19 (thay đổi nếu có):
- Thông điệp chính chốt:
- Phân công thay đổi so với mục 5:
- Vướng mắc và người xử lý:
