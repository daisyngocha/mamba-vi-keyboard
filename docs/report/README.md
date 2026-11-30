# Bản nháp báo cáo (cuốn báo cáo nộp cuối kỳ)

Viết bằng Markdown để review qua PR như code; bản Word theo mẫu HUST (`Mamba_BaoCao_TongHop_v1.docx`, máy Ngọc Hà) là
**bản chính** và được ghép ở tuần 4. Số liệu chỉ lấy từ `logs/`, `figures/` (sinh bởi `notebooks/figures.ipynb`) và
`docs/data_notes.md` — không nhập tay số mới. Sau tag `results-v1` (Q17) số liệu không đổi nữa.

## Ánh xạ mục trong file Word ↔ file nháp

Đánh số theo **file Word**. Hai file nháp đầu tiên (`ch2_du_lieu.md`, `ch3_mo_hinh.md`) viết trước khi có khung Word nên
đánh số riêng; khi ghép, dùng cột "Mục Word". Mục 4.7 Selective Copying trong khung Word bỏ (không thuộc thiết kế thực
nghiệm v1) → khi ghép, đánh số lại 4.8 → 4.7, 4.9 → 4.8, 4.10 → 4.9. Số bảng, hình trong các file nháp là tạm thời.

| Mục Word | Nội dung | File nháp (mục trong file) | Người viết | Trạng thái |
|---|---|---|---|---|
| Chương 1 | Giới thiệu, RQ1–RQ3 | `ch1_gioi_thieu.md` | Ngọc Hà | nháp 01/12, chờ review |
| Chương 2 | Cơ sở lý thuyết | — (viết thẳng trong Word) | Ngọc Hà | xong trong Word |
| 3.1 | Tổng quan hệ thống | — | Ngọc Hà | chưa viết |
| 3.2 | Dữ liệu | `ch2_du_lieu.md` (2.1–2.7) | Thu Hằng | nháp 29/11, chờ review |
| 3.3 | Mô hình Transformer | `ch3_mo_hinh.md` (3.3) | Duyên Hà | nháp 29/11, chờ review |
| 3.4 | Mô hình Mamba | `ch3_mo_hinh.md` (3.2) | Tiến Dũng | nháp 29/11, chờ review |
| 3.5 | Cân bằng số tham số, giao thức so sánh | `ch3_mo_hinh.md` (3.1, 3.4) | Ngọc Hà | nháp 29/11, chờ review |
| 3.6 | Sinh gợi ý top-3 | `ch3_6_goi_y_demo.md` (3.6) | Thanh Hằng | nháp 01/12, chờ review |
| 3.7 | Demo bàn phím | `ch3_6_goi_y_demo.md` (3.7) | Thanh Hằng | nháp 01/12, chờ review |
| 4.1–4.2 | Thiết lập thực nghiệm, chỉ số | `ch4_thuc_nghiem.md` | Ngọc Hà | nháp 01/12; chờ 2 dòng Q16 trong Bảng 4.2 |
| 4.3 | RQ1 – Độ chính xác | `ch4_thuc_nghiem.md` | Thanh Hằng | chưa viết; đoạn cuối chờ Q16 |
| 4.4 | RQ2 – Chi phí huấn luyện | `ch4_thuc_nghiem.md` | Thanh Hằng | chưa viết |
| 4.5 | RQ3 – Chạy trên thiết bị | `ch4_thuc_nghiem.md` | Tiến Dũng | nháp 01/12, chờ review |
| 4.6 | Khám phá: 4.6.1 ngữ cảnh dài · 4.6.2 ngoại suy · 4.6.3 copy8 · 4.6.4 ngân sách | `ch4_thuc_nghiem.md` | Thanh Hằng · Duyên Hà · Thu Hằng · Ngọc Hà | 4.6.2, 4.6.3 nháp 01/12; 4.6.1 chưa viết; 4.6.4 chờ Q16 |
| ~~4.7~~ | ~~Selective Copying~~ | bỏ | — | — |
| 4.8 | Phân tích lỗi | `ch4_thuc_nghiem.md` | Thu Hằng | nháp 01/12, chờ review |
| 4.9 | Demo | `ch4_thuc_nghiem.md` | Thanh Hằng | nháp 01/12; chờ ảnh chụp, video, đo lại trên máy demo |
| 4.10 | Thảo luận | `ch4_thuc_nghiem.md` | Ngọc Hà | chưa viết; sau Q16 |
| Chương 5 | Kết luận, hạn chế, hướng phát triển | `ch5_ket_luan.md` | Ngọc Hà | chưa viết; sau Q16 |

**Quy ước:** ai sửa `ch4_thuc_nghiem.md` thì chỉ sửa mục của mình (bảng đầu file ghi người viết từng mục) để tránh xung
đột khi merge. Chỗ còn thiếu đánh dấu `*[CẦN BỔ SUNG …]*`.

Khi review: sửa thẳng vào file, ghi rõ chỗ nào khác code/số liệu trong PR. Hình kiến trúc vẽ bằng draw.io (Project
Claude: `Mamba_Architecture`, `Mamba_Block_and_Scan`, `Transformer_Architecture`), xuất PNG vào `docs/figures/`.
