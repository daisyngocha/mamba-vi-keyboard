# Độ trễ demo (scripts/demo_latency.py)

CPU: Intel(R) Xeon(R) Processor @ 2.10GHz · 1 luồng · Linux · PyTorch 2.15.0+cu132 · fp32 · trung bình 2 lần đo, mỗi lần lấy trung vị qua các phím.
Câu ngắn 59 ký tự; đoạn dán 4.000 ký tự (văn xuôi từ `docs/report/ch1_gioi_thieu.md`, `docs/report/ch5_ket_luan.md`), gõ tiếp 57 ký tự.

| Tình huống | Mamba | Transformer |
|---|---|---|
| Gõ câu ngắn (59 ký tự) | 36 ms/phím | 20 ms/phím |
| Lần dán đoạn 4.000 ký tự (nạp lại 1 lần) | 3.638 ms | 449 ms |
| Gõ tiếp sau khi dán | 35 ms/phím, trạng thái 0,45 MB | 359 ms/phím, KV cache 12,0 MB |

Ngữ cảnh cuối: Mamba 4.057 ký tự (toàn bộ), Transformer 1.024 ký tự cuối.
