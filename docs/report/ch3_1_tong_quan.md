# Chương 3. Phương pháp và cài đặt — 3.1. Tổng quan hệ thống

> **Bản nháp 01/12** (Ngọc Hà review). Mục 3.1 theo đánh số file Word. Các mục 3.2–3.7 ở `ch2_du_lieu.md`,
> `ch3_mo_hinh.md`, `ch3_6_goi_y_demo.md` (ánh xạ ở `README.md`).

## 3.1. Tổng quan hệ thống

Hệ thống gồm năm khối nối tiếp nhau: dữ liệu → huấn luyện → sinh gợi ý → đánh giá → demo. Hai mô hình dùng chung mọi khối; chỉ phần lõi của mô hình là khác (Hình 3.1).

```
Wikipedia tiếng Việt ──► data/prepare.py ──► train/val/test.bin, vocab.json, typing_sim.jsonl
                                                   │
                                                   ▼
configs/*.yaml ──► train.py ──► checkpoint ──► evaluate/ ──► logs/*_eval.json, logs/latency/*.csv
                    │  models/mamba_lm.py            │  bpc.py · suggest.py · ksr.py              │
                    │  models/transformer_lm.py      │  latency.py · errors.py · compare_windows  ▼
                    ▼                                ▼                              notebooks/figures.ipynb
               logs/<lượt>.csv                demo/app.py (CPU)                     → figures/ (bảng, hình)
```

**Hình 3.1.** Luồng xử lý từ dữ liệu đến demo *[vẽ lại bằng draw.io khi ghép Word]*.

**Bảng 3.0.** Các thành phần chính (mã nguồn: github.com/daisyngocha/mamba-vi-keyboard)

| Khối | Thành phần | Vai trò | Mục |
|---|---|---|---|
| Dữ liệu | `data/prepare.py`, `data/loader.py` | Tải, lọc, chuẩn hóa NFC, chia tập theo bài, xây từ vựng 275 ký tự, mã hóa thành file nhị phân; `get_batch` lấy cửa sổ ngẫu nhiên tái lập được theo (seed, bước) | 3.2 |
| Mô hình | `models/base.py`, `mamba_lm.py`, `transformer_lm.py` | Phần dùng chung (embedding, chuẩn hóa cuối, lớp đầu ra gắn trọng số với embedding) và hai lõi; giao diện `forward`, `prefill`, `step` giống nhau | 3.3–3.5 |
| Huấn luyện | `train.py`, `configs/` | Vòng lặp dùng chung: AdamW, lịch learning rate cosine, fp16, lưu và chạy tiếp checkpoint khi Kaggle ngắt phiên, log CSV | 3.5, 4.1 |
| Đo hiệu năng | `bench.py`, `evaluate/latency.py` | Tốc độ và bộ nhớ khi huấn luyện theo L (Câu hỏi 2); độ trễ mỗi phím và trạng thái khi gợi ý theo T (Câu hỏi 3) | 4.4, 4.5 |
| Gợi ý, đánh giá | `evaluate/suggest.py`, `bpc.py`, `ksr.py`, `errors.py`, `compare_windows.py` | Beam search top-3; BPC test; Top-k, KSR; phân loại lỗi; so từng cửa sổ | 3.6, 4.2–4.8 |
| Demo | `demo/live.py`, `demo/app.py` | Bàn phím chạy hai mô hình song song trên CPU | 3.7, 4.9 |
| Tổng hợp | `notebooks/figures.ipynb` (sinh bởi `scripts/build_figures_nb.py`) | Mọi bảng và hình của Chương 4 sinh tự động từ `logs/`, không nhập số tay | Chương 4 |

**Hạ tầng.** Huấn luyện và đánh giá chạy trên Kaggle (GPU Tesla T4), mỗi lượt là một phiên "Save & Run All" của notebook `train_run.ipynb` hoặc `eval_run.ipynb`; dữ liệu, wheel `mamba-ssm` và checkpoint được chia sẻ qua các Kaggle Dataset riêng tư của nhóm. Môi trường Kaggle được cố định để mọi lượt dùng cùng phiên bản thư viện. Mã nguồn quản lý trên GitHub: mỗi thay đổi đi qua một Pull Request được trưởng nhóm review; log và kết quả của từng lượt cũng được đưa vào kho mã qua Pull Request.

**Tái lập và kiểm soát chất lượng.**

- Mọi quyết định kỹ thuật (backend Mamba, fp16, số ký tự huấn luyện, cách kiểm định, …) được ghi kèm lý do vào `docs/decisions.md` (Q1–Q19).
- Định nghĩa chỉ số được chốt trong `docs/eval_spec.md` trước khi chấm.
- Bộ kiểm thử tự động (`tests/`, hơn 100 test chạy được trên CPU) kiểm tra từng thành phần: tính nhân quả, sinh từng bước khớp chạy cả chuỗi, chạy tiếp từ checkpoint cho đúng kết quả, beam search khớp vét cạn, demo khớp hàm chấm điểm.
- Số liệu được khóa bằng tag `results-v1` trước khi viết báo cáo và slide (Q17); tag `results-v1.1` bổ sung Hình 7 và số đo demo, không đổi số thực nghiệm (Q21).
