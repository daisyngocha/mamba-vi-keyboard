# Chương 4. Thực nghiệm và đánh giá

> **Bản nháp 01/12, bổ sung 4.3, 4.4, 4.6.1, 4.10 ngày 01/12 chiều.** Đánh số mục theo file Word `Mamba_BaoCao_TongHop_v1.docx` (mục 4.7 Selective Copying bỏ — không
> thuộc thiết kế thực nghiệm v1; khi ghép Word đánh số lại 4.8 → 4.7, …). Số bảng, hình là tạm thời; đánh số lại khi ghép.
> Mọi số liệu lấy từ `figures/` (sinh bởi `notebooks/figures.ipynb`) và `logs/`; không nhập tay số mới.
>
> | Mục | Người viết | Người review | Trạng thái |
> |---|---|---|---|
> | 4.1–4.2 Thiết lập, chỉ số | Ngọc Hà | Thanh Hằng | nháp 01/12 |
> | 4.3 Câu hỏi 1, 4.4 Câu hỏi 2 | Thanh Hằng | Ngọc Hà | nháp 01/12 |
> | 4.5 Câu hỏi 3 | Tiến Dũng | Duyên Hà | nháp 01/12 |
> | 4.6 Khám phá | Duyên Hà (4.6.2), Thu Hằng (4.6.3), Ngọc Hà (4.6.4) | chéo | nháp 01/12 |
> | 4.8 Phân tích lỗi | Thu Hằng | Tiến Dũng | nháp 01/12 |
> | 4.9 Demo | Thanh Hằng | Ngọc Hà | nháp 01/12; số đo, Hình 4.6 lấy từ video demo (Q20) |
> | 4.10 Thảo luận | Ngọc Hà | cả nhóm | nháp 01/12 |

## 4.1. Thiết lập thực nghiệm

### 4.1.1. Môi trường và phần cứng

**Bảng 4.1.** Môi trường thực nghiệm

| Hạng mục | Huấn luyện, đánh giá chất lượng, Câu hỏi 2, Câu hỏi 3 (GPU) | Câu hỏi 3 trên CPU | Demo |
|---|---|---|---|
| Phần cứng | Kaggle, 1 GPU NVIDIA Tesla T4 (16 GB) | Kaggle, Intel Xeon 2,0 GHz, **1 luồng** | Laptop Dell Vostro 14 5410 (máy quay video demo), Intel Core i5-11320H 3,2 GHz, RAM 16 GB, Windows; demo chạy **1 luồng** (mặc định `demo.app`) |
| Độ chính xác số | fp16 (autocast + GradScaler khi huấn luyện; autocast khi đánh giá) | fp32 | fp32 |
| Phần mềm | Python 3.13, PyTorch 2.11.0, CUDA 13.0; `mamba-ssm` 2.3.2.post1, `causal-conv1d` 1.7.0 (nhóm tự build, lưu wheel) | PyTorch; Mamba chạy backend `torch` (thuần PyTorch, cùng trọng số) | PyTorch 2.14.1 (bản cu130, demo chạy trên CPU), Gradio 6.32.0; Mamba chạy backend `torch` |
| Notebook | `train_run.ipynb`, `eval_run.ipynb` | `eval_run.ipynb` với `--device cpu --threads 1` | `python -m demo.app` |

Mọi số đo tốc độ trên GPU lấy trên cùng loại GPU (T4) và ghi tên GPU vào log. Môi trường Kaggle được cố định ("Pin to original environment") để mọi lượt dùng cùng phiên bản thư viện. CPU 1 luồng được chọn làm điều kiện gần với điện thoại: mô hình nhỏ, batch 1, không có GPU.

### 4.1.2. Biến điều chỉnh và yếu tố cố định

| Loại | Biến | Giá trị |
|---|---|---|
| Biến chính | Độ dài ngữ cảnh khi huấn luyện L | 256 · 1.024 · 4.096 ký tự |
| Biến khi đo cho Câu hỏi 3 | Độ dài văn bản đã gõ T | 256 · 512 · 1.024 · 2.048 · 4.096 · 8.192 ký tự |
| Khám phá | Ngữ cảnh khi gợi ý `l_ctx` (mô hình train ở L = 1.024) | 1.024 · 2.048 · 4.096 ký tự |
| Khám phá | Ngân sách huấn luyện (L = 256, seed 0) | 200 triệu · 400 triệu ký tự (Q16) |
| Lặp lại | Seed | 0, 1, 2 ở L = 1.024; seed 0 ở L khác |

**Giữ cố định** cho mọi lượt (Chương 3, mục 3.5 và `docs/decisions.md`): số tham số (Mamba 7.199.552, Transformer 7.186.944); dữ liệu và cách chia tập; 200 triệu ký tự huấn luyện, 32.768 ký tự mỗi bước, 6.103 bước; AdamW, lr 1e-3, khởi động 2% rồi cosine; fp16; GPU T4; cấu hình gợi ý (beam 5, tối đa 10 ký tự mỗi từ, 3 gợi ý); các tập đánh giá. Số ký tự mỗi bước cố định nên ở mọi L mô hình thấy cùng lượng văn bản mỗi bước (batch = 32.768 / L chuỗi).

### 4.1.3. Danh sách lượt huấn luyện

**Bảng 4.2.** Các lượt huấn luyện (`figures/runs_summary.md`)

| Lượt | L | Seed | Ký tự huấn luyện | Val BPC tốt nhất | Giờ GPU T4 |
|---|---|---|---|---|---|
| `mamba_L256_s0` | 256 | 0 | 200 triệu | 1,7151 | 0,83 |
| `transformer_L256_s0` | 256 | 0 | 200 triệu | 1,6863 | 0,43 |
| `mamba_L1024_s0` / `_s1` / `_s2` | 1.024 | 0 / 1 / 2 | 200 triệu | 1,6786 / 1,6742 / 1,6716 | 0,68 / 0,77 / 0,64 |
| `transformer_L1024_s0` / `_s1` / `_s2` | 1.024 | 0 / 1 / 2 | 200 triệu | 1,5980 / 1,5669 / 1,5807 | 0,50 / 0,45 / 0,46 |
| `mamba_L4096_s0` | 4.096 | 0 | 200 triệu | 1,6566 | 0,72 |
| `transformer_L4096_s0` | 4.096 | 0 | 200 triệu | 1,5527 | 0,69 |
| `mamba_L256_s0_c400` | 256 | 0 | 400 triệu | 1,6795 | 1,51 |
| `transformer_L256_s0_c400` | 256 | 0 | 400 triệu | 1,6288 | 0,86 |

Cả 10 lượt chính chạy đủ 6.103 bước (2 lượt 400M: 12.207 bước), không có NaN, không phải chạy tiếp từ checkpoint; tốc độ khi huấn luyện lệch số đo `bench.py` dưới 20% (kiểm tra sức khỏe, Bảng 1 trong `figures.ipynb`). Tổng 6,16 giờ GPU cho 10 lượt chính, 8,53 giờ tính cả 2 lượt 400M. Val BPC ở đây đo trên 20 cửa sổ val cố định, chỉ để theo dõi; số dùng để so sánh là BPC trên toàn bộ tập kiểm tra (mục 4.3).

## 4.2. Chỉ số đánh giá

Định nghĩa đầy đủ ở `docs/eval_spec.md`; mọi chỉ số tính giống hệt nhau cho hai mô hình, trên checkpoint cuối của mỗi lượt. Văn bản được chuẩn hóa NFC và giữ chữ hoa; "từ" là chuỗi chữ cái liên tiếp, mọi ký tự khác (khoảng trắng, dấu câu, chữ số, `<unk>`, `<doc>`) là ký tự kết thúc từ.

**Bảng 4.3.** Các chỉ số

| Khía cạnh | Chỉ số | Cách tính | Dữ liệu | Tốt hơn |
|---|---|---|---|---|
| Chất lượng mô hình | BPC (bits per character) | Số bit trung bình để mã hóa 1 ký tự, công thức dưới | Toàn bộ tập kiểm tra, 1.002.118 ký tự, cửa sổ không chồng dài L | Thấp |
| Độ chính xác gợi ý | Top-1, Top-3 | Tỷ lệ vị trí mà từ đúng là gợi ý số 1 / nằm trong 3 gợi ý; khớp chính xác cả hoa thường | 2.000 vị trí mô phỏng gõ phím (1.000 chức năng a, 1.000 chức năng b) | Cao |
| Lợi ích cho người dùng | KSR (keystroke savings rate) | Gõ lại từng ký tự; từ đúng có trong 3 gợi ý thì chạm chọn (1 phím). KSR = (số ký tự − số phím thực bấm) / số ký tự | 50 đoạn ≈ 400 ký tự (19.932 ký tự) | Cao |
| Chi phí huấn luyện (Câu hỏi 2) | Ký tự/giây, bộ nhớ GPU đỉnh, giờ GPU | `bench.py`: bước huấn luyện đầy đủ, trung vị 10 lần; giờ GPU thực tế từ log | Token ngẫu nhiên; log huấn luyện | Cao / thấp / thấp |
| Chạy trên thiết bị (Câu hỏi 3) | ms mỗi phím, kích thước trạng thái, kích thước mô hình | Nạp sẵn T ký tự, gõ tiếp 55 ký tự, đo 50 phím: `step` (cập nhật trạng thái) + 3 gợi ý; trung vị và p90 | Văn bản tập kiểm tra trước vị trí cố định | Thấp |
| Lỗi đặc thù tiếng Việt | Tỷ lệ từng loại lỗi | Phân loại các ca Top-1 sai: dấu thanh, dấu chữ, viết hoa, chữ cái gốc | Các ca Top-1 sai trong 2.000 vị trí | — |

```latex
\mathrm{BPC} = \frac{1}{N \ln 2} \sum_{t=1}^{N} -\ln p_\theta(x_t \mid x_{<t})
```

N là số ký tự được chấm. Do cửa sổ dài L không chồng nhau, ngữ cảnh trung bình của mỗi ký tự là khoảng L/2, nên BPC ở các L khác nhau không cùng điều kiện ngữ cảnh: chỉ so Mamba với Transformer **cùng L**.

**Gợi ý top-3** (mục 3.6): beam search 5 nhánh, mỗi từ tối đa 10 ký tự; điểm của từ gồm xác suất các ký tự sinh thêm và xác suất kết thúc từ ngay sau đó. Mô hình nhìn tối đa `l_ctx = L` ký tự cuối của văn bản đã gõ (trừ thí nghiệm ngoại suy, mục 4.6.2).

**So sánh và kiểm định.** Hai mô hình được so **ghép cặp**: cùng L, cùng seed, trên cùng đơn vị đo. Δ = Transformer − Mamba; p < 0,05 là có ý nghĩa thống kê.

**Bảng 4.4.** Kiểm định ghép cặp

| Chỉ số | Đơn vị ghép cặp | Kiểm định |
|---|---|---|
| BPC | Khối ≈ 10.240 ký tự liền nhau (trung bình BPC các cửa sổ trong khối) | t ghép cặp |
| Top-1, Top-3 | 2.000 vị trí | McNemar chính xác (nhị thức trên các cặp bất đồng) |
| KSR | 50 đoạn | t ghép cặp, kiểm tra lại bằng Wilcoxon |

BPC không ghép theo từng cửa sổ L ký tự vì các cửa sổ kề nhau thuộc cùng bài viết, không độc lập, làm p nhỏ một cách giả tạo (Q12). Ở L = 1.024, kết luận "mô hình A tốt hơn B" chỉ khi Δ cùng dấu ở cả 3 seed và lớn hơn dao động giữa các seed của cùng một mô hình.

## 4.3. Câu hỏi 1 – Độ chính xác gợi ý

Câu hỏi: với cùng số tham số, cùng dữ liệu và cùng ngân sách huấn luyện, gợi ý của Mamba có chính xác bằng Transformer không. Mỗi lượt được chấm trên checkpoint cuối theo mục 4.2; ở L = 1.024 báo trung bình ± độ lệch chuẩn qua 3 seed.

**Bảng 4.5.** Độ chính xác trên tập kiểm tra (L = 1.024: trung bình ± độ lệch chuẩn qua 3 seed) — `figures/rq1_suggest_table.md`

| L | Mô hình | BPC test ↓ | Top-1 | Top-3 | Top-3 (a) | Top-3 (b) | KSR |
|---|---|---|---|---|---|---|---|
| 256 | Mamba | 1,6597 | 0,475 | 0,589 | 0,782 | 0,395 | 0,311 |
| 256 | Transformer | 1,6558 | 0,481 | 0,588 | 0,781 | 0,395 | 0,323 |
| 1.024 | Mamba | 1,6171 ± 0,0027 | 0,477 ± 0,004 | 0,592 ± 0,002 | 0,782 ± 0,003 | 0,402 ± 0,004 | 0,314 ± 0,001 |
| 1.024 | Transformer | 1,5571 ± 0,0131 | 0,491 ± 0,005 | 0,606 ± 0,004 | 0,802 ± 0,006 | 0,410 ± 0,009 | 0,335 ± 0,003 |
| 4.096 | Mamba | 1,6257 | 0,471 | 0,586 | 0,771 | 0,401 | 0,310 |
| 4.096 | Transformer | 1,5557 | 0,490 | 0,602 | 0,796 | 0,408 | 0,333 |

**Bảng 4.6.** So ghép cặp, Δ = Transformer − Mamba (kiểm định theo Bảng 4.4)

| Cặp | Δ BPC | p | Δ Top-3 | p (McNemar) | Δ KSR | p |
|---|---|---|---|---|---|---|
| L256 s0 | −0,004 | 0,448 | −0,001 | 1,000 | +0,012 | 0,001 |
| L1024 s0 | −0,049 | < 0,001 | +0,008 | 0,333 | +0,019 | < 0,001 |
| L1024 s1 | −0,069 | < 0,001 | +0,018 | 0,021 | +0,024 | < 0,001 |
| L1024 s2 | −0,062 | < 0,001 | +0,016 | 0,030 | +0,021 | < 0,001 |
| L4096 s0 | −0,070 | < 0,001 | +0,016 | 0,034 | +0,023 | < 0,001 |

![Hình 4.1](../../figures/fig7_rq1_test_by_L.png)

**Hình 4.1.** BPC test, Top-3 và KSR theo L (vạch dọc: min–max qua 3 seed ở L = 1.024).

**Ở L = 256, hai mô hình tương đương.** BPC và Top-3 không khác biệt có ý nghĩa (p = 0,45 và 1,00). Transformer tiết kiệm phím hơn một chút (KSR 32,3% so với 31,1%, p = 0,001; tốt hơn ở 33/50 đoạn). Kỳ vọng "tương đương ở ngữ cảnh ngắn" (Mô tả bài toán mục 7) đúng với BPC và Top-k.

**Ở L ≥ 1.024, Transformer chính xác hơn một cách ổn định.** BPC thấp hơn 0,05–0,07 bit, KSR cao hơn khoảng 2 điểm phần trăm (p < 0,001 ở cả 4 cặp), Top-3 cao hơn khoảng 1,5 điểm (p < 0,05 ở 3/4 cặp). Ở L = 1.024, Δ cùng dấu ở cả 3 seed và lớn hơn nhiều so với dao động giữa các seed của từng mô hình (độ lệch chuẩn BPC 0,003 với Mamba, 0,013 với Transformer), nên đạt tiêu chí kết luận ở mục 4.2.

**Chênh lệch nhỏ hơn khi nhìn từ phía người dùng.** 0,06 bit BPC tương ứng khoảng 1,5 điểm Top-3 và 2 điểm KSR: trên 100 phím gõ, bàn phím dùng Transformer tiết kiệm thêm khoảng 2 phím so với Mamba (33,5 so với 31,4 phím).

**Chức năng (b) khó hơn nhiều so với (a)** ở cả hai mô hình: Top-3 khoảng 40% so với 78–80%, vì đoán từ tiếp theo khi chưa có chữ cái nào là bài toán mở hơn. Lợi thế của Transformer chủ yếu nằm ở chức năng (a) (+2 điểm ở L = 1.024).

**Không phải do Mamba chưa học đủ.** Huấn luyện gấp đôi (400 triệu ký tự) làm khoảng cách nới rộng về phía Transformer thay vì thu hẹp (mục 4.6.4). Lý do của khoảng cách được phân tích ở mục 4.6.3: Transformer chép lại được các chuỗi lặp trong ngữ cảnh.

## 4.4. Câu hỏi 2 – Chi phí huấn luyện theo độ dài ngữ cảnh

Câu hỏi: tốc độ huấn luyện và bộ nhớ thay đổi thế nào khi độ dài chuỗi L tăng. Nhóm đo bằng `bench.py` (một bước huấn luyện đầy đủ gồm forward, backward và cập nhật tham số; 32.768 ký tự mỗi bước; trung vị 10 lần đo sau khởi động; T4, fp16) ở L từ 256 tới 16.384, và đối chiếu với thời gian huấn luyện thực tế của các lượt chính. L = 8.192 và 16.384 chỉ đo tốc độ, không huấn luyện.

**Bảng 4.7.** Tốc độ huấn luyện, bộ nhớ đỉnh và thời gian thực tế theo L — `figures/rq2_table.md`

| L | Transformer (ký tự/giây) | Mamba (ký tự/giây) | Mamba / Transformer | Bộ nhớ đỉnh T / M (MB) | Giờ GPU thực tế T / M |
|---|---|---|---|---|---|
| 256 | 138.489 | 65.623 | 0,47 | 2.728 / 2.742 | 0,43 / 0,83 |
| 1.024 | 119.801 | 73.838 | 0,62 | 2.729 / 2.669 | 0,47 / 0,70 |
| 4.096 | 80.813 | 79.934 | 0,99 | 2.732 / 2.662 | 0,69 / 0,72 |
| 8.192 | 58.644 | 83.543 | 1,42 | 2.736 / 2.662 | – |
| 16.384 | 34.415 | 84.228 | 2,45 | 2.746 / 2.662 | – |

*Giờ GPU thực tế ở L = 1.024 là trung bình 3 seed.*

![Hình 4.2](../../figures/fig3_train_speed_mem_vs_L.png)

**Hình 4.2.** Tốc độ huấn luyện (trái) và bộ nhớ GPU đỉnh (phải) theo L.

**Tốc độ của Mamba gần như không đổi theo L, của Transformer giảm dần; hai đường gặp nhau ở L ≈ 4.096.** Khi L tăng từ 256 lên 16.384, Transformer chậm đi 4 lần (138 → 34 nghìn ký tự/giây) vì phần attention tốn O(L²) phép tính; Mamba còn nhanh lên một chút (66 → 84 nghìn ký tự/giây) vì chi phí tuyến tính theo L và chuỗi dài giúp kernel quét song song tận dụng GPU tốt hơn. Vượt L = 4.096, Mamba nhanh hơn, gấp 2,45 lần ở L = 16.384. Kỳ vọng "khi L tăng, Mamba huấn luyện nhanh hơn" (Mô tả bài toán mục 7) đúng, nhưng chỉ từ L ≈ 4.096 trở lên với mô hình 7,2 triệu tham số trên T4.

**Ở L ngắn, Transformer nhanh hơn gần gấp đôi.** Với chuỗi ngắn, phần attention rẻ và Transformer chủ yếu là các phép nhân ma trận lớn, rất hiệu quả trên GPU; Mamba có 8 block (gấp đôi số layer) và mỗi block gọi nhiều kernel nhỏ hơn (tích chập, quét chọn lọc), nên tốn chi phí khởi chạy kernel. Thời gian huấn luyện thực tế khớp xu hướng này: ở L = 256, Transformer mất 0,43 giờ, Mamba 0,83 giờ; ở L = 4.096, hai mô hình gần bằng nhau (0,69 và 0,72 giờ).

**Bộ nhớ đỉnh gần như bằng nhau và không đổi theo L** (khoảng 2,7 GB). Hai lý do: số ký tự mỗi bước cố định (L tăng thì số chuỗi trong batch giảm), và Transformer dùng memory-efficient attention nên không lưu ma trận attention L × L. Lợi thế bộ nhớ lý thuyết của Mamba khi huấn luyện vì thế không thể hiện ở cấu hình này; bộ nhớ chỉ khác biệt rõ khi sinh gợi ý (mục 4.5).

## 4.5. Câu hỏi 3 – Khả năng chạy trên thiết bị

Câu hỏi: khi văn bản đã gõ dài dần, độ trễ mỗi lần gõ phím và bộ nhớ của hai mô hình thay đổi ra sao. Nhóm đo trên cặp `mamba_L1024_s0`, `transformer_L1024_s0` theo `eval_spec` mục 5: nạp sẵn T ký tự của tập kiểm tra, rồi gõ tiếp cùng 55 ký tự cho mọi T (5 phím khởi động, đo 50 phím), batch 1. Mỗi phím gồm `step` (cập nhật trạng thái bằng ký tự mới) và sinh 3 gợi ý; hai phần được đo tách riêng. Độ trễ nghiên cứu ở đây không cắt ngữ cảnh: Transformer giữ KV cache dài T kể cả khi T lớn hơn L lúc huấn luyện. Chất lượng gợi ý khi T > L được xét riêng ở mục 4.6.2.

### 4.5.1. Bộ nhớ

Kích thước trạng thái của một chuỗi sau khi nạp T ký tự khớp đúng công thức ở Chương 3:

- **Transformer:** KV cache tăng tuyến tính, 6 KB mỗi ký tự ở fp16 (12 KB ở fp32): 1,5 MB ở T = 256, 48 MB ở T = 8.192 (fp16); 96 MB ở fp32.
- **Mamba:** trạng thái cố định 0,22 MB (fp16) hay 0,45 MB (fp32), không phụ thuộc T. Mamba chỉ tốn bằng KV cache của Transformer khi văn bản mới có khoảng 38 ký tự.

Trên GPU T4, bộ nhớ đỉnh khi gợi ý (gồm trọng số, trạng thái và 5 nhánh beam) của Transformer tăng từ 70 MB lên 585 MB khi T từ 256 lên 8.192; của Mamba giữ khoảng 53 MB. Kích thước mô hình xấp xỉ nhau: 13,7 MB ở fp16, 27,5 MB ở fp32.

### 4.5.2. Độ trễ mỗi lần gõ phím

**Bảng 4.8.** ms mỗi lần gõ phím (trung vị 50 phím; `step` + 3 gợi ý) — `figures/rq3_summary.md`

| T (ký tự đã gõ) | T4 Mamba | T4 Transformer | CPU Mamba | CPU Transformer | CPU: Transformer / Mamba |
|---|---|---|---|---|---|
| 256 | 32,3 | 25,3 | 43,1 | 95,9 | 2,2× |
| 512 | 36,1 | 26,2 | 49,9 | 135 | 2,7× |
| 1.024 | 36,6 | 25,5 | 43,7 | 249 | 5,7× |
| 2.048 | 37,0 | 26,6 | 44,8 | 515 | 11,5× |
| 4.096 | 37,1 | 20,8 | 44,8 | 808 | 18,0× |
| 8.192 | 32,0 | 32,1 | 43,6 | 2.286 | 52,5× |

*CPU: trung bình 2 lần đo ở 2 phiên Kaggle (cùng loại CPU), lệch giữa 2 lần ≤ 11,2%, phần lớn dưới 5%.*

![Hình 4.3a](../../figures/fig4_latency_vs_T.png)

**Hình 4.3a.** Câu hỏi 3 trên GPU T4, fp16: độ trễ mỗi phím (trái) và kích thước trạng thái (phải) theo T.

![Hình 4.3b](../../figures/fig4_latency_vs_T_cpu1t.png)

**Hình 4.3b.** Câu hỏi 3 trên CPU 1 luồng, fp32 (trục độ trễ thang log).

**Trên GPU T4, hai mô hình gần như phẳng theo T** (Mamba 32–37 ms, Transformer 21–32 ms mỗi phím) và Transformer còn nhanh hơn ở từng bước (`step` 4,5–4,9 ms so với 7,0–8,0 ms). Với mô hình 7,2 triệu tham số và batch 1, GPU không bị giới hạn bởi lượng phép tính mà bởi chi phí khởi chạy kernel: mỗi block Mamba gọi nhiều kernel nhỏ hơn một layer attention. Vì vậy GPU không phản ánh điều kiện của điện thoại.

**Trên CPU 1 luồng, xu hướng lý thuyết hiện rõ.** Mamba giữ 43–50 ms mỗi phím ở mọi T, trong khi Transformer tăng gần tuyến tính theo T: chậm hơn Mamba 2,2 lần ở T = 256, 5,7 lần ở T = 1.024 và 52,5 lần ở T = 8.192. Riêng phần `step`, Mamba giữ 6,7–6,9 ms còn Transformer tăng từ 7,9 lên 36,1 ms, vì truy vấn của ký tự mới phải nhìn toàn bộ KV cache.

**Phần lớn chênh lệch nằm ở bước gợi ý.** Ở T = 8.192, Transformer mất 36 ms cho `step` nhưng 2.249 ms cho 3 gợi ý: beam search nhân trạng thái thành 5 nhánh và với Transformer, mỗi bước beam chép KV cache dài T. Đây một phần là chi phí của cách cài đặt hiện tại (không chia sẻ tiền tố giữa các nhánh); một cài đặt tối ưu hơn sẽ thu hẹp khoảng cách này nhưng không đổi xu hướng, vì riêng `step` của Transformer vẫn tăng theo T.

### 4.5.3. Kết hợp với kết quả ngoại suy

Mục 4.6.2 cho thấy Transformer không dùng được ngữ cảnh dài hơn L lúc huấn luyện: Top-3 rơi từ 60% xuống 16%. Trên thiết bị thật, Transformer vì vậy phải cắt ngữ cảnh về L ký tự cuối. Khi đó KV cache bị chặn ở L (6 MB ở fp16 với L = 1.024) và độ trễ thực tế của nó trên CPU là khoảng 249 ms mỗi phím ở T = L = 1.024, chậm hơn Mamba 5,7 lần. Ngoài ra, khi văn bản dài hơn L, cửa sổ ngữ cảnh trượt theo mỗi ký tự nên Transformer phải nạp lại cả cửa sổ, trừ khi cài cơ chế cache trượt riêng. Mamba không có ràng buộc này: trạng thái giữ toàn bộ văn bản với chi phí cố định.

Bàn phím cần phản hồi đủ nhanh để người gõ không thấy trễ (thường đặt mục tiêu dưới khoảng 100 ms). Trên CPU 1 luồng, Mamba đạt mức này ở mọi T; Transformer chỉ đạt khi văn bản ngắn (T = 256).

### 4.5.4. Hạn chế của phép đo

- CPU Kaggle (Xeon 2,0 GHz) khác CPU điện thoại (kiến trúc ARM, tần số và bộ đệm khác); con số tuyệt đối sẽ khác, nhóm chỉ kết luận theo xu hướng và tỷ lệ giữa hai mô hình.
- p90 của Mamba trên CPU khoảng 75 ms (trung vị 44 ms): có dao động giữa các phím. Báo cáo cả hai.
- Thời gian nạp sẵn văn bản (không tính vào độ trễ mỗi phím, chỉ xảy ra một lần) của Mamba trên CPU lâu hơn: khoảng 13 giây ở T = 8.192 so với 5 giây của Transformer, vì backend `torch` quét trạng thái tuần tự. Kernel quét song song của `mamba-ssm` chỉ chạy trên GPU.
- Chỉ đo cặp seed 0; độ trễ không phụ thuộc trọng số đã học nên kết quả áp dụng cho các seed khác.

## 4.6. Thí nghiệm khám phá

### 4.6.1. Ngữ cảnh dài có giúp gợi ý tốt hơn?

Huấn luyện với ngữ cảnh dài giúp Transformer nhưng gần như không giúp Mamba (Bảng 4.5, Hình 4.1). Khi L tăng từ 256 lên 1.024 rồi 4.096, BPC test của Transformer giảm từ 1,656 xuống 1,557 rồi 1,556, KSR tăng từ 32,3% lên 33,5%; của Mamba chỉ giảm từ 1,660 xuống 1,617 rồi tăng lại 1,626, Top-3 và KSR gần như không đổi (58,6–59,2% và 31,0–31,4%). Vì BPC ở các L khác nhau được tính với độ dài ngữ cảnh trung bình khác nhau (mục 4.2), chỉ nên đọc xu hướng; Top-3 và KSR thì cùng điều kiện ở mọi L và cho cùng kết luận. Đối với bàn phím, L = 1.024 là đủ: tăng lên 4.096 không cải thiện gợi ý ở cả hai mô hình. Mục 4.6.3 giải thích vì sao Mamba không tận dụng được ngữ cảnh dài.

### 4.6.2. Ngoại suy độ dài

Câu hỏi: mô hình huấn luyện với ngữ cảnh L = 1.024 có dùng được ngữ cảnh dài hơn khi gợi ý không. Nhóm chấm lại cặp `L1024_s0` với `l_ctx` = 2.048 và 4.096 ký tự (`python -m evaluate.ksr --l_ctx N --skip_ksr`): cùng 2.000 vị trí, chỉ khác số ký tự mô hình được nhìn; BPC tính trên cửa sổ không chồng dài `l_ctx`.

**Bảng 4.10.** Ngoại suy độ dài, cặp L1024 seed 0 — `figures/extrapolation_table.md` (bảng đầy đủ gồm cả cặp L256 × 400M ở 16×)

| `l_ctx` | Mamba BPC | Mamba Top-3 (a / b) | Transformer BPC | Transformer Top-3 (a / b) |
|---|---|---|---|---|
| 1.024 (= L) | 1,620 | 0,594 (0,781 / 0,407) | 1,571 | 0,602 (0,801 / 0,402) |
| 2.048 | 1,609 | 0,592 (0,776 / 0,407) | 2,689 | 0,162 (0,272 / 0,052) |
| 4.096 | 1,605 | 0,593 (0,777 / 0,408) | 4,044 | 0,155 (0,262 / 0,048) |

![Hình 4.4](../../figures/fig5_extrapolation.png)

**Hình 4.4.** BPC (trái) và Top-3 (phải) theo tỉ lệ ngữ cảnh khi gợi ý / L lúc huấn luyện: cặp L = 1.024 (1×, 2×, 4×) và cặp L = 256 × 400M (1×, 16×; nét chấm chỉ nối 2 điểm đo).

**Transformer không ngoại suy được.** Chỉ cần ngữ cảnh dài gấp đôi L, BPC tăng từ 1,57 lên 2,69 bit và Top-3 rơi từ 60,2% xuống 16,2%; chức năng (b) gần như mất hẳn (5,2%). Mã hóa vị trí RoPE chỉ được học với các khoảng cách tới L; với vị trí và khoảng cách lớn hơn, các góc quay chưa từng gặp làm attention phân bố sai (Su và cộng sự, 2021). Nhóm không áp dụng các kỹ thuật mở rộng ngữ cảnh cho RoPE vì nằm ngoài phạm vi so sánh.

**Mamba giữ nguyên, thậm chí tốt hơn nhẹ.** Top-3 dao động trong 0,2 điểm; BPC giảm nhẹ từ 1,620 xuống 1,605 do trung bình mỗi ký tự có ngữ cảnh dài hơn. Trạng thái của Mamba được cập nhật tuần tự theo cùng một quy tắc ở mọi vị trí, không phụ thuộc vị trí tuyệt đối, nên không có khái niệm "vị trí chưa từng gặp". Kết quả này cùng chiều với bài báo Mamba, nơi Mamba ngoại suy được ở tác vụ Induction Heads tới chuỗi dài gấp 4.000 lần độ dài huấn luyện, trong khi các biến thể attention thất bại ngay khi vượt quá khoảng gấp 2 (Gu & Dao, 2023). Nhóm kiểm chứng điều này trên mô hình ngôn ngữ thật, ở mức gấp 2–4 lần.

**Ngoại suy tới 16 lần.** Khi chấm 2 lượt 400M (mục 4.6.4, train L = 256), nhóm chấm thêm với `l_ctx` = 4.096, tức gấp 16 lần L. Kết quả cùng chiều và rõ hơn: Transformer có BPC 4,88 và Top-3 8,0% (từ 1,60 và 61,1% ở `l_ctx` = L); Mamba có BPC giảm từ 1,627 xuống 1,575, Top-3 giữ 59,7% (từ 59,8%). Đáng chú ý, Mamba này chỉ học trên chuỗi 256 ký tự nhưng ở ngữ cảnh 4.096 có BPC thấp hơn Mamba học trên chuỗi 4.096 ký tự (1,575 so với 1,626, cùng cách chia cửa sổ). So sánh này chỉ mang tính gợi ý vì hai lượt khác ngân sách huấn luyện (400 so với 200 triệu ký tự).

Hệ quả cho ứng dụng đã nêu ở mục 4.5.3: trên thiết bị, Transformer bắt buộc cắt ngữ cảnh về L, còn Mamba giữ được toàn bộ văn bản đã gõ.

### 4.6.3. Vì sao Transformer chính xác hơn ở ngữ cảnh dài: chép lại chuỗi lặp

Kết quả Câu hỏi 1 cho thấy Transformer có BPC thấp hơn Mamba 0,05–0,07 bit ở L ≥ 1.024. Để tìm chỗ khác biệt, nhóm so BPC của hai mô hình trên **từng cửa sổ** của tập kiểm tra (`evaluate/compare_windows.py`, cặp seed 0) và liên hệ với một đặc trưng của văn bản:

- **copy8** = tỷ lệ vị trí trong cửa sổ mà chuỗi 8 ký tự kết thúc tại đó đã xuất hiện trước đó trong cùng cửa sổ, tức phần văn bản có thể chép lại từ ngữ cảnh (tên riêng lặp lại, danh sách, bảng).

Giả thuyết: attention truy cập trực tiếp mọi ký tự trong ngữ cảnh nên chép lại chuỗi lặp dễ dàng; Mamba phải nén ngữ cảnh vào trạng thái cố định (8 × 736 × 16 giá trị), nên khó nhớ chính xác chuỗi đã gặp xa.

**Bảng 4.11.** Δ BPC = Transformer − Mamba theo nhóm copy8 (âm: Transformer tốt hơn) — `figures/copy8_table.md`

| L | Số cửa sổ | Transformer tốt hơn ở | r(Δ, copy8) | copy8 thấp (< trung vị) | copy8 trung bình | copy8 cao (≥ p90) |
|---|---|---|---|---|---|---|
| 256 | 3.914 | 44,4% cửa sổ | −0,44 | +0,023 | −0,007 | −0,116 |
| 1.024 | 978 | 65,7% cửa sổ | −0,42 | −0,019 | −0,055 | −0,168 |

![Hình 4.5](../../figures/fig6_delta_bpc_by_copy8.png)

**Hình 4.5.** Δ BPC theo mức lặp trong cửa sổ.

**Giả thuyết được ủng hộ.** Δ tương quan âm vừa phải với copy8 ở cả hai L (r ≈ −0,43): cửa sổ càng nhiều chuỗi lặp, Transformer càng thắng. Ở 10% cửa sổ lặp nhiều nhất, Transformer tốt hơn 0,12 bit (L = 256) và 0,17 bit (L = 1.024). Ngược lại, ở nửa số cửa sổ ít lặp nhất với L = 256, Mamba còn nhỉnh hơn (+0,023). Các cửa sổ Transformer thắng đậm nhất là danh sách lặp khuôn: danh sách loài cùng chi ("Muntiacus …", "Vespa …"), danh sách đội tham dự giải đấu (`logs/analysis/hard_window_copy8.txt`).

Điều này cũng giải thích mục 4.6.1: khi L tăng, cửa sổ chứa nhiều chuỗi để chép hơn, Transformer tận dụng được còn Mamba thì không, nên ở L = 1.024 Transformer tốt hơn ở cả ba nhóm copy8 và khoảng cách lớn dần theo copy8. Đây chính là sự đánh đổi mà bài báo Mamba nêu ở mục 3.1: attention hiệu quả vì không nén ngữ cảnh (giữ nguyên KV cache) nhưng vì vậy tốn kém, còn mô hình hồi quy hiệu quả vì trạng thái hữu hạn nhưng bị giới hạn bởi mức độ trạng thái nén được ngữ cảnh (Gu & Dao, 2023). Cơ chế chọn lọc giúp Mamba giải được các tác vụ nhớ có chọn lọc (Selective Copying, Induction Heads), nhưng ở quy mô 7,2 triệu tham số, trạng thái cố định vẫn không giữ được hết các chuỗi lặp dài trong văn bản thật.

Hạn chế: copy8 chỉ là một đặc trưng đơn giản (|r| ≈ 0,43, giải thích khoảng 18% phương sai của Δ); chỉ phân tích cặp seed 0.

### 4.6.4. Độ nhạy theo ngân sách huấn luyện

Câu hỏi: Transformer chính xác hơn ở L ≥ 1.024 (mục 4.3) có phải vì Mamba chưa học đủ với 200 triệu ký tự không? Lý do đặt câu hỏi: ở cuối các lượt 200M, val BPC vẫn còn giảm (Q10). Nhóm huấn luyện lại cặp L = 256, seed 0 với 400 triệu ký tự (12.207 bước, lịch learning rate kéo dài theo số bước, mọi yếu tố khác giữ nguyên) và chấm như các lượt chính. **Quy tắc kết luận đặt trước khi có số** (Q16): so mức giảm BPC test của từng mô hình từ 200 lên 400 triệu ký tự; nếu Mamba giảm nhiều hơn Transformer từ 0,02 bit trở lên thì kết luận Mamba hưởng lợi từ huấn luyện lâu hơn.

**Bảng 4.13.** Cặp L = 256, seed 0 ở hai ngân sách huấn luyện — `figures/budget_table.md`

| Lượt | Ký tự huấn luyện | Val BPC tốt nhất | Giảm val 1.000 bước cuối | Val − train (bit) | BPC test | Top-3 | KSR |
|---|---|---|---|---|---|---|---|
| Mamba | 200 triệu | 1,7151 | +0,0084 | 0,24 | 1,6597 | 0,589 | 0,311 |
| Transformer | 200 triệu | 1,6863 | +0,0194 | 0,16 | 1,6558 | 0,588 | 0,323 |
| Mamba | 400 triệu | 1,6795 | **−0,0038** | **0,30** | 1,6266 | 0,598 | 0,320 |
| Transformer | 400 triệu | 1,6288 | +0,0039 | 0,19 | 1,5973 | 0,611 | 0,335 |

**Cả hai mô hình đều tốt lên, nhưng Transformer tốt lên nhiều hơn.** BPC test của Mamba giảm 0,033 bit, của Transformer giảm 0,059 bit. Chênh mức giảm (Mamba − Transformer) là −0,025 bit, tức theo quy tắc đặt trước, Mamba **không** hưởng lợi từ huấn luyện lâu hơn nhiều hơn Transformer. Kết quả rơi vào chiều ngược lại: khoảng cách nới rộng về phía Transformer. Ở 200 triệu ký tự hai mô hình gần như ngang nhau (Δ BPC = −0,004, p = 0,45); ở 400 triệu ký tự Transformer tốt hơn rõ (Δ BPC = −0,029, p < 0,001; Δ KSR = +0,015, p < 0,001; Δ Top-3 = +0,013, p = 0,067).

**Mamba bắt đầu khớp quá mức, Transformer thì chưa.** Ở lượt 400M, val BPC của Mamba tăng lại trong 1.000 bước cuối (thấp nhất 1,6795, cuối 1,6833) và khoảng cách val − train tăng từ 0,24 lên 0,30 bit; val BPC của Transformer vẫn còn giảm. Lưu ý: 400 triệu ký tự là khoảng 8 lượt qua cùng 50 triệu ký tự train, nên thí nghiệm đo tác động của huấn luyện lâu hơn trên cùng dữ liệu, không phải thêm dữ liệu mới.

**Kết luận:** lợi thế độ chính xác của Transformer không đến từ việc Mamba chưa học đủ; với cùng dữ liệu, huấn luyện lâu hơn còn làm khoảng cách lớn hơn. Thông điệp chính (Q18) giữ nguyên. Hạn chế: chỉ 1 seed, chỉ L = 256; quy tắc ban đầu chỉ có hai nhánh (Mamba lợi hơn / không nhạy), nhóm bổ sung nhánh thứ ba "Transformer lợi hơn" khi có số và nêu rõ ở đây.

## 4.8. Phân tích lỗi

Nhóm phân loại các ca Top-1 sai (gợi ý số 1 khác từ đúng) theo `eval_spec` mục 6 (`evaluate/errors.py`), kiểm tra lần lượt: chỉ khác vị trí đặt dấu thanh (ví dụ "thủy" / "thuỷ"); sai dấu thanh ("đa" thay vì "đã"); sai dấu chữ (^, ˘, móc, đ); chỉ khác hoa thường; khác cả hoa thường lẫn dấu; còn lại là sai chữ cái gốc.

**Bảng 4.12.** Phân loại ca Top-1 sai (tỷ lệ trên số ca sai, gộp hai chức năng) — `figures/errors_table.md`

| Lượt | Số ca Top-1 sai / 2.000 | Sai dấu thanh | Sai dấu chữ | Sai viết hoa | Sai chữ cái gốc | Trong đó từ đúng viết hoa |
|---|---|---|---|---|---|---|
| `mamba_L256_s0` | 1.049 | 0,5% | 0,2% | 0,1% | 99,2% | 28% |
| `transformer_L256_s0` | 1.038 | 0,5% | 0,2% | 0,2% | 99,1% | 26% |
| `mamba_L1024_s0` | 1.047 | 0,6% | 0,2% | 0,1% | 99,1% | 28% |
| `transformer_L1024_s0` | 1.027 | 0,6% | 0,3% | 0,2% | 98,9% | 26% |
| `mamba_L4096_s0` | 1.058 | 0,7% | 0,1% | 0,1% | 99,1% | 27% |
| `transformer_L4096_s0` | 1.020 | 0,8% | 0,1% | 0,2% | 98,9% | 24% |

*Các seed 1, 2 ở L = 1.024 cho kết quả tương tự (`figures/errors_table.md`). Không lượt nào có ca "khác vị trí dấu" hay "khác cả hoa thường lẫn dấu".*

**Lỗi dấu và hoa thường rất hiếm**: dưới 1,5% số ca sai ở mọi lượt, ở cả hai mô hình. Lo ngại ban đầu rằng mô hình mức ký tự hay nhầm dấu thanh tiếng Việt (gợi ý "đa" thay vì "đã") không xảy ra: khi sai, mô hình chọn hẳn một từ khác. Ví dụ hiếm hoi ở `mamba_L1024_s0` (gợi ý số 1 → từ đúng): "giá → giả", "tự → từ", "thị → thì". Phần lớn các ca này xảy ra ở chức năng (a), khi chữ cái đầu đã gõ khớp và mô hình chỉ còn chọn dấu.

**Khoảng 1/4 ca sai chữ cái gốc có từ đúng viết hoa** (24–28%): tên riêng và chữ đầu câu, vốn khó đoán từ ngữ cảnh. Ví dụ ở chức năng (b): đáp án "Katz" (tên người) khi mô hình gợi ý "của". Một phần đáp án còn là từ nước ngoài lấy nguyên từ văn bản (mục 3.2.4).

**Hai mô hình sai theo cùng một kiểu.** Tỷ lệ các loại lỗi gần như trùng nhau giữa Mamba và Transformer ở mọi L; Transformer chỉ có ít ca sai hơn (1.008–1.038 so với 1.038–1.058). Điểm khác giữa hai mô hình vì vậy nằm ở việc chọn đúng từ (mục 4.6.3), không phải ở đặc thù chính tả tiếng Việt.

Chức năng (b) khó hơn nhiều so với (a): Top-1 khoảng 28–30% so với 67–68% (cặp L1024 s0), vì đoán từ tiếp theo khi chưa có chữ cái nào là bài toán mở hơn.

## 4.9. Demo

Demo bàn phím (`demo/app.py`, mục 3.7) chạy hai mô hình song song trên CPU: mỗi lần gõ, giao diện hiện 3 gợi ý của Mamba và 3 gợi ý của Transformer, kèm thời gian phản hồi; bấm một gợi ý để chèn từ. Demo dùng checkpoint có val BPC tốt nhất của mỗi mô hình ở L = 1.024 (`mamba_L1024_s2`, `transformer_L1024_s1`, quyết định Q15).

![Hình 4.6](../../figures/demo_screenshot.png)

**Hình 4.6.** Giao diện demo trên laptop, CPU 1 luồng (khung hình từ video demo). (a) Gõ câu ngắn: hai mô hình cho gợi ý gần giống nhau, cùng phản hồi dưới 100 ms. (b) Dán đoạn văn khoảng 4.000 ký tự rồi gõ tiếp: Mamba vẫn chỉ cập nhật trạng thái 1–2 bước (0,45 MB) mỗi lần gõ, Transformer phải nạp lại cửa sổ 1.024 ký tự cuối (KV cache 12 MB) nên chậm khoảng 6 lần. Số ms trong ảnh là của đúng một lần cập nhật; Bảng 4.14 báo trung vị.

Số đo lấy từ video demo quay trên laptop của nhóm (Bảng 4.1, CPU 1 luồng, fp32; quyết định Q20). Kịch bản: gõ một câu ngắn từng ký tự; xóa hết, dán một đoạn văn xuôi 3.999 ký tự và gõ tiếp 9 ký tự. Số ms trên giao diện gồm cả cập nhật ngữ cảnh lẫn 3 gợi ý. Nhóm đọc dòng trạng thái của từng khung hình; mỗi lần dòng này đổi là một lần cập nhật. Khi gõ nhanh, giao diện gộp vài phím vào một lần cập nhật, nên trung vị đoạn câu ngắn chỉ tính các lần cập nhật đúng 1 phím (`figures/demo_video_latency.md`).

**Bảng 4.14.** Độ trễ trong demo (laptop, CPU 1 luồng; trung vị, khoảng trong ngoặc)

| Tình huống | Mamba | Transformer |
|---|---|---|
| Gõ câu ngắn (dưới 30 ký tự; 15 lần cập nhật 1 phím) | 62 ms/phím (33–97) | 29 ms/phím (17–63) |
| Lần dán đoạn 3.999 ký tự (nạp lại một lần) | 3.722 ms | 609 ms |
| Gõ tiếp sau khi dán (6 lần cập nhật) | 60,5 ms/phím (40–91), trạng thái 0,45 MB | 381 ms/phím (345–556), KV cache 12 MB |

Demo minh họa đúng kết quả Câu hỏi 3. Với văn bản ngắn, hai mô hình đều phản hồi dưới 100 ms và Transformer nhanh hơn khoảng 2 lần. Khi văn bản dài, Mamba vẫn chỉ cần 1–2 bước cập nhật trạng thái mỗi lần gõ, còn Transformer (giới hạn 1.024 ký tự cuối theo mục 4.6.2) phải nạp lại cả cửa sổ ngữ cảnh mỗi phím nên chậm hơn khoảng 6 lần, vượt ngưỡng 100 ms của bàn phím. Đo lặp bằng `scripts/demo_latency.py` trên một máy Linux khác (Xeon 2,1 GHz, 1 luồng; `figures/demo_latency.md`) cho cùng xu hướng: sau khi dán, Mamba 35 ms và Transformer 359 ms mỗi phím.

Đổi lại, **lần dán đoạn dài là lúc Mamba chậm**: nạp khoảng 4.000 ký tự mất 3,7 giây, gấp khoảng 6 lần Transformer. Trên CPU, Mamba chạy backend `torch` với vòng quét tuần tự theo từng ký tự (mục 3.4), còn Transformer xử lý cả cửa sổ song song và chỉ nạp 1.024 ký tự cuối. Chi phí này chỉ xảy ra một lần mỗi khi dán; trên GPU, kernel quét song song của `mamba-ssm` sẽ rút ngắn đáng kể. Trên bàn phím điện thoại, có thể nạp phần dán ở luồng nền trong khi vẫn cho người dùng gõ tiếp. Gợi ý trong demo giống hệt hàm gợi ý dùng khi chấm điểm (kiểm chứng bằng `tests/test_demo.py`).

Video demo: `demo/demo_mamba_transformer_45s.mp4` (46 giây, có chú thích, dùng cho slide); bản quay gốc 67 giây: `demo/demo_mamba_transformer.mp4`.

## 4.10. Thảo luận

**Trả lời ba câu hỏi nghiên cứu.**

- **Câu hỏi 1:** Ở ngữ cảnh ngắn (L = 256) hai mô hình chính xác ngang nhau; ở L ≥ 1.024, Transformer chính xác hơn ổn định (BPC thấp hơn 0,05–0,07 bit, Top-3 cao hơn khoảng 1,5 điểm, KSR cao hơn khoảng 2 điểm). Khoảng cách không do Mamba chưa học đủ (mục 4.6.4) mà do Transformer chép lại được chuỗi lặp trong ngữ cảnh (mục 4.6.3).
- **Câu hỏi 2:** Mamba huấn luyện với tốc độ gần như không đổi theo L, Transformer chậm dần; Mamba chỉ nhanh hơn từ L ≈ 4.096. Bộ nhớ huấn luyện như nhau ở cấu hình của nhóm.
- **Câu hỏi 3:** Mamba phù hợp hơn để chạy trên thiết bị. Trên CPU 1 luồng, độ trễ mỗi phím của Mamba không đổi (43–50 ms), của Transformer tăng theo văn bản đã gõ (96 ms → 2,3 giây); trạng thái Mamba cố định 0,45 MB. Transformer còn không dùng được ngữ cảnh dài hơn L (mục 4.6.2), nên trên thiết bị phải cắt ngữ cảnh và vẫn chậm hơn Mamba 5,7 lần ở T = 1.024.

**Đối chiếu với kỳ vọng ban đầu** (Mô tả bài toán mục 7):

| Kỳ vọng | Kết quả | Đánh giá |
|---|---|---|
| Độ chính xác tương đương ở L ngắn | Tương đương ở L = 256; Transformer hơn ở L ≥ 1.024 | Đúng một phần |
| Khi L tăng, Mamba huấn luyện nhanh hơn và tốn ít bộ nhớ hơn | Nhanh hơn từ L ≈ 4.096; bộ nhớ như nhau | Đúng về tốc độ, chưa thể hiện về bộ nhớ |
| Khi văn bản dài dần, độ trễ và bộ nhớ của Mamba không đổi, của Transformer tăng | Đúng trên CPU; trên GPU T4 cả hai phẳng | Đúng trong điều kiện gần thiết bị |

**Đối chiếu với bài báo Mamba.** Bài báo cho thấy Mamba theo kịp Transformer++ về perplexity ở quy mô 125 triệu – 1,3 tỷ tham số, huấn luyện trên hàng tỷ token, khoảng cách càng thu hẹp khi chuỗi dài. Kết quả của nhóm ở quy mô rất nhỏ (7,2 triệu tham số, 200 triệu ký tự, mức ký tự) không lặp lại điều đó về độ chính xác. Các khác biệt có thể giải thích: quy mô mô hình và dữ liệu nhỏ hơn hàng trăm lần, nên trạng thái cố định (8 × 736 × 16 giá trị) hạn chế hơn; mô hình hóa mức ký tự với nhiều chuỗi lặp (tên riêng, danh sách trên Wikipedia) có lợi cho cơ chế chép của attention; và Transformer của nhóm là một baseline thông thường (RoPE, GELU), không phải công thức Transformer++. Ngược lại, các tính chất về hiệu quả mà bài báo nêu — chi phí tuyến tính khi huấn luyện, trạng thái cố định khi sinh, ngoại suy độ dài — đều được xác nhận.

**Đánh đổi và lựa chọn cho bàn phím.** Kết quả cho thấy một sự đánh đổi, không phải một bên thắng hoàn toàn: Transformer chính xác hơn khoảng 2 phím trên 100 phím gõ, Mamba nhanh hơn nhiều lần và tốn bộ nhớ cố định khi chạy trên CPU. Với bàn phím điện thoại, nơi mỗi phím phải được phản hồi trong khoảng 100 ms trên CPU di động và văn bản có thể dài, nhóm chọn Mamba (Q18).

**Ảnh hưởng của cách cài đặt tới kết luận.**

- Phần lớn chênh lệch độ trễ của Transformer nằm ở beam search, vì mỗi bước chép KV cache cho 5 nhánh. Một cài đặt chia sẻ cache giữa các nhánh sẽ thu hẹp khoảng cách, nhưng không đảo chiều: riêng bước cập nhật của Transformer vẫn tăng theo văn bản đã gõ.
- Mamba trên CPU chạy bằng backend `torch` (thuần PyTorch). Bước cập nhật một ký tự đơn giản nên không bị ảnh hưởng nhiều, nhưng nạp sẵn văn bản dài chậm hơn Transformer (quét tuần tự).
- Trên GPU T4 với mô hình nhỏ và batch 1, độ trễ bị chi phối bởi chi phí khởi chạy kernel, nên không phản ánh xu hướng lý thuyết; đây là lý do nhóm đo thêm trên CPU (Q14).

**Mối đe dọa tới tính hợp lệ.** Chỉ có 3 seed ở L = 1.024 và 1 seed ở các cấu hình khác; tập kiểm tra chỉ 107 bài viết; dữ liệu là văn bách khoa; CPU Kaggle khác CPU điện thoại; thí nghiệm ngân sách chỉ ở L = 256. Các kết luận chính dựa trên Δ cùng dấu qua 3 seed và kiểm định ghép cặp, nên ít bị ảnh hưởng bởi dao động ngẫu nhiên; con số tuyệt đối về độ trễ thì cần đo lại trên thiết bị thật.

## Tài liệu trích dẫn trong chương
- Gu, A., & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. arXiv:2312.00752.
- Su, J. và cộng sự (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv:2104.09864.
- Thư viện Gradio (demo). Xem `docs/references.md`.
