# Kết quả sơ bộ tuần 2 — cho họp review 03/12

Người viết: TN, 29/11. Số liệu từ `figures/` (sinh bởi `notebooks/figures.ipynb` trên `logs/` ở main sau PR #60). Mọi
số dưới đây là GPU Tesla T4, fp16, 200 triệu ký tự huấn luyện mỗi lượt; L = 1.024 có 3 seed (mean ± std), L khác 1 seed.

## 1. Đã có

10/10 lượt huấn luyện đạt kiểm tra sức khỏe (`figures/runs_summary.md`); Câu hỏi 1 chấm đủ 10 lượt (BPC toàn bộ test,
Top-1/Top-3 trên 2.000 vị trí, KSR trên 50 đoạn, phân loại lỗi); Câu hỏi 2 từ `bench.py` + thời gian huấn luyện thực tế;
Câu hỏi 3 trên T4 cho cặp L1024 seed 0. Tổng giờ GPU huấn luyện: 6,16 giờ (10 lượt).

## 2. Câu hỏi 1 — Độ chính xác

**Bảng A.** Trung bình (L = 1.024: mean ± std qua 3 seed)

| L | Model | BPC test ↓ | Top-1 | Top-3 | KSR |
|---|---|---|---|---|---|
| 256 | Mamba | 1,6597 | 0,475 | 0,589 | 0,311 |
| 256 | Transformer | 1,6558 | 0,481 | 0,588 | 0,323 |
| 1.024 | Mamba | 1,6171 ± 0,0027 | 0,477 ± 0,004 | 0,592 ± 0,002 | 0,314 ± 0,001 |
| 1.024 | Transformer | 1,5571 ± 0,0131 | 0,491 ± 0,005 | 0,606 ± 0,004 | 0,335 ± 0,003 |
| 4.096 | Mamba | 1,6257 | 0,471 | 0,586 | 0,310 |
| 4.096 | Transformer | 1,5557 | 0,490 | 0,602 | 0,333 |

**Bảng B.** So ghép cặp (Δ = Transformer − Mamba; kiểm định theo `eval_spec` mục 8)

| Cặp | Δ BPC | p | Δ Top-3 | p (McNemar) | Δ KSR | p |
|---|---|---|---|---|---|---|
| L256 s0 | −0,004 | 0,448 | −0,001 | 1,000 | +0,012 | 0,001 |
| L1024 s0 | −0,049 | <0,001 | +0,008 | 0,333 | +0,019 | <0,001 |
| L1024 s1 | −0,069 | <0,001 | +0,018 | 0,021 | +0,024 | <0,001 |
| L1024 s2 | −0,062 | <0,001 | +0,016 | 0,030 | +0,021 | <0,001 |
| L4096 s0 | −0,070 | <0,001 | +0,016 | 0,034 | +0,023 | <0,001 |

**Đọc kết quả**
- **L = 256**: tương đương về BPC và Top-k (p lớn); Transformer tiết kiệm phím hơn một chút (KSR +1,2 điểm, p = 0,001, tốt hơn ở 33/50 đoạn). Kỳ vọng "tương đương ở L ngắn" (Mô tả bài toán mục 7) đúng một phần.
- **L ≥ 1.024: Transformer tốt hơn ổn định** — BPC thấp hơn 0,05–0,07 bit, KSR cao hơn 2 điểm (p < 0,001 ở cả 4 cặp), Top-3 cao hơn ≈ 1,5 điểm (p < 0,05 ở 3/4 cặp). Δ cùng dấu ở cả 3 seed và lớn hơn nhiều so với dao động giữa seed (std BPC 0,003 / 0,013).
- **Mamba gần như không hưởng lợi từ ngữ cảnh dài**: BPC 1,660 → 1,617 → 1,626 (L 256 → 1.024 → 4.096), Top-3 và KSR không đổi; Transformer 1,656 → 1,557 → 1,556. (BPC ở các L khác nhau không cùng điều kiện ngữ cảnh — `eval_spec` mục 1 — nên chỉ đọc xu hướng.)
- **Lỗi dấu và hoa/thường rất ít**: < 1,5% ca Top-1 sai ở mọi lượt; khi sai, model chọn hẳn từ khác. ≈ 1/4 ca sai có từ đúng viết hoa (tên riêng, đầu câu).
- BPC từng cửa sổ (L256): Mamba tốt hơn ở 55,6% cửa sổ, Transformer thắng đậm ở đoạn khó (Mamba BPC > 2,5: Δ −0,23). Giả thuyết: attention chép lại chuỗi đã có trong ngữ cảnh — **chờ Thu Hằng chạy `evaluate/compare_windows.py`** (đặc trưng `copy8`).

## 3. Câu hỏi 2 — Huấn luyện theo L (`figures/rq2_table.md`)

| L | Transformer ký tự/s | Mamba ký tự/s | Mamba / Transformer | Giờ GPU thực tế T / M |
|---|---|---|---|---|
| 256 | 138.489 | 65.623 | 0,47 | 0,43 / 0,83 |
| 1.024 | 119.801 | 73.838 | 0,62 | 0,47 / 0,70 |
| 4.096 | 80.813 | 79.934 | 0,99 | 0,69 / 0,72 |
| 8.192 (khám phá) | 58.644 | 83.543 | 1,42 | – |
| 16.384 (khám phá) | 34.415 | 84.228 | 2,45 | – |

Tốc độ Mamba gần như không đổi theo L, Transformer giảm dần; hai đường gặp nhau ở L ≈ 4.096, vượt đó Mamba nhanh hơn. Bộ nhớ đỉnh ≈ 2,7 GB ở cả hai và mọi L (batch theo ký tự cố định; Transformer dùng memory-efficient attention). Kỳ vọng "L tăng thì Mamba nhanh hơn" đúng, nhưng điểm giao ở L ≈ 4.096 với model 7,2M tham số trên T4.

## 4. Câu hỏi 3 — Gợi ý khi văn bản đã gõ dài dần (`figures/rq3_table.md`, T4)

| T | Transformer ms/phím (step) | Mamba ms/phím (step) | Bộ nhớ đỉnh T / M (MB) | State T / M (MB) |
|---|---|---|---|---|
| 256 | 25,3 (4,5) | 32,3 (7,0) | 70 / 53 | 1,50 / 0,22 |
| 1.024 | 25,5 (4,6) | 36,6 (7,0) | 121 / 55 | 6,00 / 0,22 |
| 4.096 | 20,8 (4,6) | 37,1 (8,0) | 329 / 54 | 24,00 / 0,22 |
| 8.192 | 32,1 (4,9) | 32,0 (7,0) | 585 / 53 | 48,00 / 0,22 |

- **Bộ nhớ đúng kỳ vọng**: KV cache Transformer tăng tuyến tính 6 KB/ký tự (48 MB ở 8.192), bộ nhớ đỉnh 70 → 585 MB; Mamba cố định 0,22 MB state, ≈ 53 MB đỉnh.
- **Độ trễ trên T4 chưa cho Mamba lợi thế**: cả hai gần như phẳng theo T; Mamba chậm hơn ở từng bước (7 vs 4,5 ms). Model nhỏ, batch 1 nên GPU bị giới hạn bởi chi phí khởi chạy kernel, mỗi block Mamba gọi nhiều kernel nhỏ hơn. Chạy thử CPU 1 luồng (trọng số ngẫu nhiên) cho thấy xu hướng kỳ vọng rõ: T = 4.096 Transformer 352 / Mamba 28 ms/phím → **cần đo CPU với checkpoint thật** (Q14).

## 5. Kết luận tạm và câu hỏi mở cho họp 03/12

1. Với ngân sách 200 triệu ký tự và 7,2M tham số, **Transformer chính xác hơn Mamba ở L ≥ 1.024**; Mamba **huấn luyện nhanh hơn từ L ≈ 4.096** và **tốn ít bộ nhớ khi gợi ý**. Thông điệp báo cáo là trade-off, không phải "Mamba thắng" — Mô tả bài toán mục 7: kết quả khác kỳ vọng cũng là phát hiện cần phân tích.
2. Vì sao Mamba không tận dụng được ngữ cảnh dài? Hướng kiểm tra: `compare_windows` (copy8), ngoại suy `--l_ctx` cho checkpoint L1024, (tùy chọn) 2 lượt L256 × 400M ký tự (Q10).
3. Câu hỏi 3 cần số đo CPU để trả lời câu "phù hợp hơn cho bàn phím trên thiết bị".

## 6. Đề xuất kế hoạch tuần 3 (04–10/12) — chốt trong họp

| Việc | Người | Ghi chú |
|---|---|---|
| Câu hỏi 3 trên CPU 1 luồng: `evaluate.latency --device cpu --threads 1` cho cặp L1024 s0 | Tiến Dũng | Kaggle CPU; T ∈ {256…4.096} nếu 8.192 quá lâu |
| Ngoại suy độ dài: `evaluate.ksr --l_ctx 2048/4096 --skip_ksr` cho cặp L1024 s0 | Duyên Hà | Thí nghiệm khám phá mục 6 |
| Chạy `compare_windows` L256, L1024; viết phân tích lỗi + cửa sổ khó | Thu Hằng | Chương 4 phần khám phá |
| Demo bàn phím (`demo/app.py`), video 30–45 giây | Thanh Hằng | Slide 8 |
| Chương 1, 4, 5; khung slide với hình từ `figures/` (mốc 06/12) | Ngọc Hà | `docs/slides_outline.md` |
| (Tùy chọn) 2 lượt L256 × 400M để kiểm tra độ nhạy ngân sách | — | Chỉ nếu còn quota GPU |

## 7. Kết quả mới (30/11) — làm sớm từ kế hoạch tuần 3

Ba thí nghiệm tuần 3 đã xong ngày 30/11 (PR #65–#69): Câu hỏi 3 trên CPU, ngoại suy độ dài, cửa sổ khó (copy8). Hình và bảng
sinh bởi `notebooks/figures.ipynb`: `fig4_latency_vs_T_cpu1t.png`, `rq3_summary.md`, `fig5_extrapolation.png`,
`extrapolation_table.md`, `fig6_delta_bpc_by_copy8.png`, `copy8_table.md`.

### 7.1. Câu hỏi 3 trên CPU 1 luồng: lợi thế của Mamba hiện rõ

CPU Kaggle Intel Xeon 2,0 GHz, 1 luồng, fp32, batch 1; cặp L1024 s0; trung bình 2 lần đo (lệch ≤ 11%, phần lớn < 5%).
ms/phím = step + 3 gợi ý (beam 5), trung vị 50 phím (`figures/rq3_summary.md`):

| T | CPU Mamba | CPU Transformer | Transformer / Mamba | T4 Mamba | T4 Transformer |
|---|---|---|---|---|---|
| 256 | 43,1 | 95,9 | 2,2× | 32,3 | 25,3 |
| 1.024 | 43,7 | 249 | 5,7× | 36,6 | 25,5 |
| 4.096 | 44,8 | 808 | 18,0× | 37,1 | 20,8 |
| 8.192 | 43,6 | 2.286 | 52,5× | 32,0 | 32,1 |

- **Mamba không đổi theo T** (43–50 ms/phím; step 6,7–6,9 ms), Transformer tăng gần tuyến tính. Trên T4 cả hai phẳng
  vì bị giới hạn bởi chi phí khởi chạy kernel (mục 4) → CPU mới phản ánh điều kiện thiết bị.
- **Phần lớn chênh lệch nằm ở beam search**: Transformer T = 8.192 có step 36 ms nhưng gợi ý 2.249 ms, vì mỗi bước beam
  chép KV cache dài T × 5. Đây là chi phí của cách cài đặt hiện tại; tính riêng step Transformer vẫn tăng (7,9 → 36 ms),
  Mamba đứng yên.
- State fp32: Mamba 0,45 MB cố định, Transformer 3 → 96 MB. Model fp32 ≈ 27,5 MB.
- Lưu ý khi báo cáo: p90 Mamba ≈ 75 ms (trung vị 44); thời gian nạp ngữ cảnh (không tính vào ms/phím) của Mamba trên CPU
  lâu hơn (13,3 s ở T = 8.192, so với 4,7 s) do backend torch quét tuần tự — hạn chế của cài đặt.

### 7.2. Ngoại suy độ dài: Transformer hỏng khi ngữ cảnh vượt L, Mamba giữ nguyên

Cặp L1024 s0, Kaggle T4 fp16; Top-k trên cùng 2.000 vị trí (`figures/extrapolation_table.md`):

| l_ctx | Mamba BPC | Mamba Top-3 | Transformer BPC | Transformer Top-3 |
|---|---|---|---|---|
| 1.024 (= L) | 1,620 | 0,594 | 1,571 | 0,602 |
| 2.048 | 1,609 | 0,592 | 2,689 | 0,162 |
| 4.096 | 1,605 | 0,593 | 4,044 | 0,155 |

- Transformer với RoPE không ngoại suy được: vượt L thì Top-3 rơi từ 60% xuống 16%. Mamba ổn định, BPC còn giảm nhẹ.
- **Hệ quả cho Câu hỏi 3**: trên thiết bị, Transformer bắt buộc cắt ngữ cảnh về L ký tự cuối → con số thực tế của nó trên CPU là
  khoảng 250 ms/phím (T = 1.024), chậm hơn Mamba 5,7 lần; KV cache khi đó bị chặn ở L nhưng phải tính lại khi cửa sổ
  trượt. Câu "bộ nhớ Transformer tăng mãi theo văn bản" trong báo cáo cần sửa cho chính xác theo ý này.

### 7.3. Vì sao Transformer chính xác hơn: chép lại chuỗi lặp từ ngữ cảnh

BPC từng cửa sổ test của cặp s0 (`figures/copy8_table.md`), Δ = Transformer − Mamba (âm: Transformer tốt hơn):

| L | Số cửa sổ | r(Δ, copy8) | Δ copy8 thấp | Δ copy8 trung bình | Δ copy8 cao (≥ p90) |
|---|---|---|---|---|---|
| 256 | 3.914 | −0,44 | +0,023 | −0,007 | −0,116 |
| 1.024 | 978 | −0,42 | −0,019 | −0,055 | −0,168 |

- Giả thuyết được ủng hộ: cửa sổ càng có nhiều chuỗi 8 ký tự lặp lại, Transformer càng thắng; ở L = 256 trên đoạn ít lặp
  Mamba còn nhỉnh hơn. Ví dụ cửa sổ Transformer thắng đậm nhất là danh sách lặp (tên loài "Muntiacus…", "Vespa…", "Cúp
  Thaco") — `logs/analysis/hard_window_copy8.txt`.
- Ở L = 1.024 Δ âm ở cả 3 nhóm và lớn dần theo copy8: ngữ cảnh dài có nhiều chuỗi để chép hơn, Mamba phải nén vào trạng
  thái cố định — khớp với việc Mamba gần như không hưởng lợi từ L dài (mục 2).

### 7.4. Thông điệp chính đề xuất (chốt ở họp 03/12)

Với 7,2M tham số và 200 triệu ký tự huấn luyện: **Transformer chính xác hơn trong phạm vi độ dài đã huấn luyện** nhờ chép
lại được chuỗi lặp từ ngữ cảnh; **Mamba ổn định khi văn bản vượt độ dài huấn luyện, có độ trễ và bộ nhớ không đổi** —
trên CPU nhanh hơn Transformer 2,2× ở T = 256 và 5,7× ở T = L = 1.024. Với bàn phím chạy trên thiết bị (cần phản hồi
dưới khoảng 100 ms), Mamba phù hợp hơn; đổi lại chấp nhận Top-3 thấp hơn khoảng 1–1,5 điểm.

Việc còn lại của kế hoạch tuần 3: demo hoàn chỉnh (giữ `TypingContext`, test, video), Q16 (2 lượt L256 × 400M), báo cáo
và slide.

## 8. Độ nhạy ngân sách huấn luyện (Q16, 01/12)

Cặp L = 256, seed 0 huấn luyện lại với 400 triệu ký tự (`figures/budget_table.md`, Bảng 8; báo cáo mục 4.6.4).
BPC test giảm: Mamba 0,033, Transformer 0,059 bit → theo quy tắc đặt trước, Mamba **không** hưởng lợi hơn từ huấn luyện
lâu hơn; khoảng cách nới rộng về phía Transformer (Δ BPC −0,004, p = 0,45 ở 200M → −0,029, p < 0,001 ở 400M; KSR
+0,015, p < 0,001). Mamba 400M bắt đầu khớp quá mức (val tăng lại ở 1.000 bước cuối, val − train 0,30 bit). Kèm theo:
ở `l_ctx` = 16 × L, Mamba giữ Top-3 59,7%, Transformer còn 8,0%. **Thông điệp chính Q18 giữ nguyên** (Q19).
