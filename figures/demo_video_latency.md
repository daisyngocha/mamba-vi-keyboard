# Độ trễ demo đọc từ video (`demo/demo_mamba_transformer.mp4`)

Nguồn số cho Bảng 4.14 và slide 17 (quyết định Q20). Video quay trên laptop Dell Vostro 14 5410 (Intel Core i5-11320H, RAM 16 GB, Windows), `python -m demo.app`
(mặc định CPU 1 luồng, fp32), checkpoint `mamba_L1024_s2`, `transformer_L1024_s1` (Q15). Mamba nhìn toàn bộ văn bản,
Transformer nhìn 1.024 ký tự cuối.

Cách đọc: tách video thành 10 khung hình/giây, đọc dòng trạng thái của mỗi mô hình (OCR, đối chiếu bằng mắt các số sau
khi dán). Mỗi lần dòng trạng thái đổi là một lần cập nhật giao diện. Gõ nhanh thì Gradio gộp vài phím vào một lần cập
nhật ("2 step", "4 step"), nên trung vị chỉ tính trên các lần cập nhật đúng 1 phím ở đoạn câu ngắn. Số ms là độ trễ
của một lần cập nhật: cập nhật ngữ cảnh + 3 gợi ý (beam 5).

## Tóm tắt

| Tình huống | Mamba | Transformer |
|---|---|---|
| Gõ câu ngắn (dưới 30 ký tự; 15 lần cập nhật 1 phím) | trung vị 62 ms/phím (33–97 ms) | trung vị 29 ms/phím (17–63 ms) |
| Lần dán đoạn 3.999 ký tự (nạp lại 1 lần) | 3.722 ms | 609 ms |
| Gõ tiếp sau khi dán (9 ký tự, 6 lần cập nhật) | trung vị 60,5 ms/phím (40–91 ms), trạng thái 0,45 MB | trung vị 381 ms/phím (345–556 ms), KV cache 12,00 MB |

Khoảng trong ngoặc tính trên mọi lần cập nhật của đoạn đó (kể cả lần gộp nhiều phím).
Sau khi dán: Transformer chậm hơn Mamba khoảng 6,3 lần (381 / 60,5). Lần dán: Mamba chậm hơn Transformer khoảng 6,1 lần.

## Chi tiết

**Lần dán** (giây 40,8 của video)

| Mô hình | ms | Thao tác hiển thị | Ngữ cảnh | Trạng thái |
|---|---|---|---|---|
| Mamba | 3.722 | nạp lại 3.999 ký tự 3.679 ms + gợi ý 43 ms | toàn bộ 3.999 ký tự | 0,45 MB |
| Transformer | 609 | nạp lại 1.024 ký tự 277 ms + gợi ý 331 ms | 1.024 ký tự cuối (cửa sổ trượt) | 12,00 MB |

**Gõ tiếp sau khi dán** (giây 45,9–59,4)

| # | Mamba | Thao tác Mamba | Transformer | Thao tác Transformer |
|---|---|---|---|---|
| 1 | 91 ms | 1 step 18 ms + gợi ý 73 ms | 556 ms | nạp lại 1.024 ký tự 289 ms + gợi ý 267 ms |
| 2 | 63 ms | 2 step 15 ms + gợi ý 48 ms | 368 ms | nạp lại 1.024 ký tự 264 ms + gợi ý 103 ms |
| 3 | 40 ms | 1 step 11 ms + gợi ý 29 ms | 382 ms | nạp lại 1.024 ký tự 273 ms + gợi ý 109 ms |
| 4 | 64 ms | 1 step 10 ms + gợi ý 54 ms | 380 ms | nạp lại 1.024 ký tự 263 ms + gợi ý 117 ms |
| 5 | 53 ms | 2 step 15 ms + gợi ý 39 ms | 345 ms | nạp lại 1.024 ký tự 254 ms + gợi ý 91 ms |
| 6 | 58 ms | 1 step 9 ms + gợi ý 50 ms | 429 ms | nạp lại 1.024 ký tự 238 ms + gợi ý 190 ms |

**Gõ câu ngắn, các lần cập nhật đúng 1 phím** (giây 1,7–24,8; thứ tự theo thời gian)

- Mamba (ms): 68, 50, 45, 55, 55, 38, 66, 53, 62, 89, 74, 65, 33, 64, 72
- Transformer (ms): 31, 24, 17, 36, 29, 18, 22, 34, 51, 46, 35, 29, 19, 17, 63
- Ngoài ra: phím đầu (nạp lại 1 ký tự) 68 / 35 ms; 2 lần "không đổi" (chỉ gợi ý) 39 / 20 và 48 / 28 ms;
  3 lần gộp phím: 2 step 71 / 21 ms, 4 step 91 / 44 ms, 4 step 97 / 50 ms.

## Đối chiếu

`figures/demo_latency.md` (`scripts/demo_latency.py`, máy Linux Xeon 2,1 GHz, 1 luồng, trung vị qua các phím, 2 lần đo)
cho cùng xu hướng: câu ngắn 36 / 20 ms; lần dán 3.638 / 449 ms; gõ tiếp sau khi dán 35 / 359 ms mỗi phím.
