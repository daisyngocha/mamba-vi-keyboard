# Đặc tả đánh giá (Hướng dẫn Tuần 1 mục 8 · Mô tả bài toán mục 4.2–4.3)

Owner: ĐG. Mọi chỉ số trong báo cáo tính đúng theo trang này; thay đổi phải qua PR và ghi vào `docs/decisions.md`.
Áp dụng như nhau cho Mamba và Transformer: cùng checkpoint cuối của lượt chạy, cùng tập, cùng cấu hình gợi ý.
Cài đặt: `evaluate/bpc.py` (mục 1), `evaluate/suggest.py` (mục 2), `evaluate/ksr.py` (mục 3–4, gọi luôn mục 1 và 6),
`evaluate/latency.py` (mục 5), `evaluate/errors.py` (mục 6), `notebooks/figures.ipynb` (mục 8). Chạy bằng `notebooks/eval_run.ipynb`.

> **Cập nhật tuần 2 (29/11).** Bổ sung theo cài đặt đã merge (PR #41–#48, #60), không đổi định nghĩa chỉ số:
> ngữ cảnh KSR (mục 4), fp16 là mặc định khi đánh giá (mục 0), `<unk>`/`<doc>` là ký tự kết thúc từ (mục 0),
> định dạng `typing_sim` (mục 3), cách đo cho Câu hỏi 3 và công thức state Mamba dùng `d_conv` (mục 5), 3 loại lỗi thêm (mục 6),
> kiểm định thống kê (mục 8, mới).

## 0. Quy ước chung
- **Văn bản**: NFC, **giữ chữ hoa** (Q2). Văn bản người dùng gõ cũng qua NFC trước khi encode.
- **Từ** = âm tiết gồm toàn chữ cái (`str.isalpha()`), tách theo khoảng trắng. Ký tự kết thúc từ = mọi ký tự không phải chữ cái (khoảng trắng, dấu câu, xuống dòng, chữ số) **và hai token đặc biệt `<unk>`, `<doc>`** (không phải chữ cái dù tên token có chữ).
- **Ngữ cảnh**: model nhìn tối đa `L_ctx` ký tự cuối của văn bản đã gõ; mặc định `L_ctx = L` lúc huấn luyện. Thí nghiệm ngoại suy đổi `L_ctx` (mục 6); kết quả ghi khóa riêng có hậu tố `_ctx<L_ctx>` (vd `bpc_ctx2048`, `topk_ctx2048`), không ghi đè kết quả chính.
- **Cấu hình gợi ý cố định**: beam 5, sinh tối đa 10 ký tự mỗi từ, trả 3 từ. GPU T4, batch 1 (trừ BPC).
- **Độ chính xác số**: mọi phép đánh giá chạy **fp16** (autocast, cùng Q8 lúc huấn luyện); trạng thái Mamba và KV cache cùng kiểu với autocast. fp32 chỉ dùng khi chạy trên CPU (mục 5) hoặc trong test. Ghi `dtype` vào `_eval.json`.
- **Báo cáo**: tại L = 1.024 báo mean ± std trên 3 seed; L khác 1 seed. Kết quả mỗi lượt ghi `logs/<run_name>_eval.json` (khóa `bpc`, `topk`, `errors`, `ksr`), chi tiết từng vị trí Top-k ghi `logs/<run_name>_suggest.jsonl`, độ trễ ghi `logs/latency/<run_name>_<thiết bị>.csv`.

## 1. BPC (chất lượng mô hình)
- Trên **toàn bộ `test.bin`** (1.002.118 ký tự), cắt thành các cửa sổ **không chồng nhau** dài L: cửa sổ i có đầu vào `ids[iL : (i+1)L]`, nhãn lệch 1 ký tự → mỗi ký tự (trừ ký tự đầu file) được chấm đúng 1 lần; bỏ phần dư cuối (< L ký tự).
- `BPC = (Σ −ln p(x_t | x_<t)) / (N · ln 2)`, N = số ký tự được chấm (kể cả `<doc>`, `<unk>`). Logits fp16, cross-entropy tính fp32.
- Ký tự đầu mỗi cửa sổ không có ngữ cảnh, ngữ cảnh trung bình ≈ L/2 → BPC ở các L khác nhau **không** so cùng điều kiện ngữ cảnh; so Mamba vs Transformer **cùng L** (cùng cửa sổ).
- Lưu thêm BPC từng cửa sổ (`per_window`) cho kiểm định ghép cặp (mục 8).
- Val BPC trong lúc train (20 cửa sổ ngẫu nhiên cố định) chỉ để theo dõi, **không** đưa vào bảng kết quả.

## 2. Hàm gợi ý `suggest(model, vocab, typed, k=3)`
- **(a) hoàn thành từ**: `typed` kết thúc giữa từ → `prefix` = phần chữ cái sau ký tự kết thúc cuối cùng. Ứng viên = `prefix + phần sinh thêm` (phần sinh thêm có thể rỗng nếu `prefix` đã là một từ).
- **(b) từ tiếp theo**: `typed` kết thúc bằng ký tự kết thúc → `prefix = ""`, ứng viên phải có ≥ 1 chữ cái.
- **Điểm** của ứng viên `w` = `Σ log p(ký tự sinh thêm) + log p(kết thúc | typed + w)`, trong đó `p(kết thúc)` = tổng xác suất các ký tự không phải chữ cái (gồm `<unk>`, `<doc>`). Có hạng tử kết thúc để không ưu tiên từ cụt.
- Beam search theo từng ký tự, chỉ mở rộng bằng chữ cái; giữ 5 nhánh; dừng ở 10 ký tự. Lấy 3 ứng viên **khác nhau** điểm cao nhất (hòa điểm → thứ tự từ điển). Dừng sớm khi điểm tốt nhất còn mở rộng được đã kém hơn ứng viên thứ 3 (không đổi kết quả so với chạy đủ 10 ký tự; `tests/test_suggest.py` so với vét cạn).
- Ngữ cảnh được nạp tăng dần bằng `step()` khi còn vừa `L_ctx`; vượt `L_ctx` thì nạp lại `L_ctx` ký tự cuối bằng `prefill()` (`evaluate/common.TypingContext`). Văn bản đã gõ rỗng → ngữ cảnh `[<doc>]`.

## 3. Top-1 / Top-3 trên `typing_sim.jsonl`
- Tập mô phỏng do `data/prepare.py` sinh: 2.000 vị trí ngẫu nhiên trong test (1.000 mode a, 1.000 mode b). **Định dạng chốt** (giữ nguyên như `prepare.py` sinh), mỗi dòng: `{"id", "mode": "a"|"b", "typed", "prefix", "target", "doc"}`; `typed` dài tối đa 4.096 ký tự (trung vị đúng 4.096). Khi chấm, `prefix` tách lại từ `typed` phải trùng `prefix` trong file.
- **Đúng** khi `target` khớp **chính xác** (cả hoa/thường) với gợi ý thứ 1 (Top-1) hoặc một trong 3 gợi ý (Top-3).
- Báo riêng (a), (b) và gộp. Chỉ số phụ: Top-3 **không phân biệt hoa/thường** (`top3_nocase`, để tách lỗi viết hoa khỏi lỗi chọn từ).
- Mọi lượt chấm **cùng 2.000 vị trí, cùng thứ tự** → so ghép cặp theo `id` (mục 8).

## 4. KSR — tỷ lệ tiết kiệm phím gõ
- Lấy **50 đoạn ≈ 400 ký tự** từ test (seed 0): bắt đầu ở đầu từ, kết thúc ở ranh giới từ (từ cuối bị cắt ngang thì bỏ cả từ), không chứa `<doc>`/`<unk>`, không chồng nhau. Mọi lượt dùng **cùng 50 đoạn** (khớp theo vị trí bắt đầu `start`).
- **Ngữ cảnh trước mỗi đoạn** = phần bài viết đứng trước đoạn đó trong `test.bin` (như văn bản người dùng đã gõ trước), chỉ trong cùng bài (giữ `<doc>` đầu bài), tối đa 4.096 ký tự; khi gõ, model nhìn `L_ctx` ký tự cuối của (ngữ cảnh + phần đã gõ của đoạn).
- Gõ lại từng đoạn, từng ký tự. Trước mỗi phím trong một từ (kể cả trước chữ cái đầu tiên), lấy 3 gợi ý. Nếu từ đúng có trong 3 gợi ý thì **chạm chọn**: tốn 1 phím, chèn phần còn lại của từ (**không** tự thêm khoảng trắng), rồi gõ tiếp ký tự sau từ.
- Ký tự không phải chữ cái luôn gõ tay.
- `KSR = (tổng số ký tự − tổng số phím thực bấm) / tổng số ký tự` (gộp 50 đoạn). Gõ không có gợi ý thì KSR = 0. Lưu thêm từng đoạn (`per_passage`: `start`, `chars`, `keys`, `selections`, `ksr`) cho kiểm định ghép cặp (mục 8).

## 5. Độ trễ và bộ nhớ khi gợi ý (Câu hỏi 3)
- Văn bản đã gõ dài `T ∈ {256, 512, 1.024, 2.048, 4.096, 8.192}` ký tự: T ký tự của test đứng ngay **trước** vị trí cố định S = 20.000. **Nạp trước** bằng `prefill()` (cho cùng trạng thái với lặp `step()`, đã kiểm trong `tests/test_*_step.py`). Thời gian nạp không tính.
- **Độ trễ 1 phím gõ** = thời gian `step(ký tự mới)` + `suggest` (beam 5, ≤ 10 ký tự). Mọi T gõ **cùng 55 ký tự** `test[S : S+55]` (chỉ độ dài ngữ cảnh thay đổi): 5 phím khởi động, đo 50 phím liên tiếp, batch 1, `cuda.synchronize` hai đầu mỗi phần (`utils.Timer`). Báo **trung vị** và p90, **tách** `step_ms` (cập nhật trạng thái — thuần kiến trúc) và `suggest_ms` (beam search). Báo trên GPU T4 fp16; tùy chọn CPU fp32 1 luồng (`--device cpu --threads 1`, gần điện thoại).
- **Bộ nhớ**: `peak_mem_mb` = `torch.cuda.max_memory_allocated` trong 50 phím đo (gồm trọng số, trạng thái, các nhánh beam) và kích thước trạng thái của 1 chuỗi sau khi nạp T ký tự (`state_nbytes`), đối chiếu công thức (fp16):
  - Transformer KV cache = `2 · n_layer · T · d_model · 2 byte` (= 6 KB/ký tự với 4 × 384)
  - Mamba = `n_layer · d_inner · (d_state + d_conv) · 2 byte`, không phụ thuộc T (= 235.520 byte ≈ 0,22 MB với 8 lớp, d_model 368 → d_inner 736, d_state 16, d_conv 4). Trạng thái tích chập giữ đủ `d_conv` cột như `mamba_ssm` (bản cũ ghi `d_conv − 1`).
- **Kích thước model** = số tham số × 2 byte (fp16), báo MB.
- **Điều kiện đúng** (test tuần 2): logits khi sinh bằng `step()` phải bằng logits khi chạy `forward` trên cả chuỗi, sai số ≤ 1e-3.
- **Không cắt ngữ cảnh** khi đo độ trễ, bộ nhớ: Transformer giữ KV cache dài T kể cả T > L lúc huấn luyện (chỉ train tới 4.096). Chất lượng gợi ý khi T > L **không** dùng trong Câu hỏi 3; ghi rõ ràng buộc này trong báo cáo.
- **Lưu ý khi diễn giải**: beam search nhân bản trạng thái thành 5 nhánh; với Transformer là chép KV cache dài T mỗi bước beam (cài đặt hiện tại, không chia sẻ tiền tố), nên `suggest_ms` phụ thuộc cách cài đặt. Trên T4, model 7,2M tham số batch 1 bị giới hạn bởi chi phí khởi chạy kernel → độ trễ gần như phẳng theo T ở cả hai model; xem thêm số đo CPU.

## 6. Thí nghiệm khám phá (Mô tả bài toán mục 4.3)
- **Ngữ cảnh dài có giúp?** BPC test, Top-3 và KSR theo L ∈ {256, 1.024, 4.096}, `L_ctx = L`.
- **Ngoại suy độ dài**: model train ở L = 1.024; chấm Top-3 với `L_ctx ∈ {1.024, 2.048, 4.096}` (dùng phần `typed` dài hơn; `typing_sim` có ngữ cảnh tới 4.096 ký tự): `python -m evaluate.ksr --run <run> --l_ctx 2048 --skip_ksr`.
- **Lỗi đặc thù tiếng Việt** (trên các ca Top-1 sai; `evaluate/errors.py`, khóa `errors`): so gợi ý số 1 với `target` (cả hai NFC), kiểm tra **theo thứ tự**, loại đầu tiên khớp được chọn:
  1. bỏ 5 dấu thanh (U+0300 huyền, U+0301 sắc, U+0303 ngã, U+0309 hỏi, U+0323 nặng): nếu giống →
     - cùng các dấu thanh, chỉ khác **vị trí** đặt dấu (vd “thủy” / “thuỷ”, quy ước cũ/mới) → **khác vị trí dấu** (`vi_tri_dau`; cùng một từ, không tính là chọn sai thanh)
     - còn lại → **sai dấu thanh** (`dau_thanh`, vd “đa” thay vì “đã”)
  2. bỏ mọi dấu phụ (kể cả ^, ˘, móc, đ → d): nếu giống → **sai dấu chữ** (`dau_chu`)
  3. nếu chỉ khác hoa/thường → **sai viết hoa** (`viet_hoa`)
  4. khác cả hoa/thường **lẫn** dấu (vd “Đã” / “đa”) → **sai hoa + dấu** (`hoa_va_dau`)
  5. còn lại → **sai chữ cái gốc** (`chu_goc`)
  6. không có gợi ý nào → `khong_goi_y`
- Tỷ lệ mỗi loại tính trên số ca Top-1 sai, báo riêng mode a, b và gộp. Kèm: số ca sai do dấu/hoa mà từ đúng vẫn nằm trong Top-3; trong nhóm `chu_goc`, số ca `target` viết hoa (tên riêng, đầu câu).

## 7. Tốc độ huấn luyện (Câu hỏi 2)
- `bench.py`: bước huấn luyện đầy đủ (forward + backward + AdamW, fp16), token ngẫu nhiên, B = 32.768 // L, trung vị 10 lần sau 3 lần khởi động → ký tự/giây, ms/bước, bộ nhớ đỉnh, OOM.
- Bổ sung từ log `train.py`: thời gian huấn luyện thực tế đến hết `train_chars` (`train_time_s` trong `_summary.json`).
- Mọi số đo tốc độ phải cùng loại GPU (T4) và ghi `gpu_name`.

## 8. So sánh Mamba vs Transformer và kiểm định thống kê
So **ghép cặp** hai model cùng L, cùng seed, trên cùng đơn vị đo (Bảng 3 `figures.ipynb`). **Δ** = Transformer − Mamba. p < 0,05 là có ý nghĩa; p lớn nghĩa là chênh lệch nằm trong dao động ngẫu nhiên.

| Chỉ số | Đơn vị ghép cặp | Kiểm định |
|---|---|---|
| BPC test | Khối ≈ 10.240 ký tự liền nhau (40 cửa sổ ở L = 256, 10 ở 1.024, 2 ở 4.096), trung bình `per_window` | t ghép cặp. **Không** dùng từng cửa sổ: cửa sổ kề nhau cùng bài viết, không độc lập (p bị nhỏ giả) |
| Top-1, Top-3 | 2.000 vị trí `typing_sim` (`hit1`, `hit3` trong `_suggest.jsonl`) | McNemar chính xác (nhị thức trên các cặp bất đồng) |
| KSR | 50 đoạn (`per_passage`, khớp theo `start`) | t ghép cặp; kiểm tra lại bằng Wilcoxon |

- **Nhiều seed** (L = 1.024): báo mean ± std của từng model qua 3 seed, và Δ, p của từng seed. Kết luận “A tốt hơn B” khi Δ cùng dấu ở cả 3 seed và lớn hơn dao động giữa các seed của cùng một model.
- Không so trực tiếp BPC giữa các L khác nhau như so cùng điều kiện (mục 1).
