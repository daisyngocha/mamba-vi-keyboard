# Chương 3. Hai mô hình so sánh

> **Bản nháp 29/11, đã review chéo 01/12** (sửa 3 chỗ cho khớp kết quả tuần 3: backend `torch` dùng cho CPU/demo,
> RoPE không ngoại suy được, nối Q16). Trong file Word: 3.1 + 3.4 → mục 3.5, 3.2 → mục 3.4, 3.3 → mục 3.3
> (`docs/report/README.md`). Mục 3.1 (giao thức chung) — TN review. **Mục 3.2 Mamba — MB (Tiến Dũng) review**, **mục 3.3
> Transformer — TF (Duyên Hà) review**: kiểm tra mô tả đúng code mình viết, sửa văn phong, bổ sung hình kiến trúc
> (có sẵn ở Project: `Mamba_Architecture.drawio.xml`, `Mamba_Block_and_Scan.drawio.xml`, `Transformer_Architecture.drawio.xml`).
> Số liệu lấy từ `configs/`, `num_params()`, `figures/runs_summary.md`, `figures/rq2_table.md`; kết quả so sánh Câu hỏi 1–3 để
> ở Chương 4.

## 3.1. Giao thức so sánh công bằng

Câu hỏi của đề tài là thay phần lõi Transformer bằng Mamba thì được và mất gì, nên mọi thứ ngoài phần lõi được giữ giống hệt nhau (quyết định Q5, Q6, Q8 trong `docs/decisions.md`):

- **Phần dùng chung** (`models/base.py`): embedding ký tự (khởi tạo N(0; 0,02)) → **lõi** → RMSNorm cuối → lớp đầu ra dùng chung trọng số với embedding. Hai mô hình chỉ khác hàm dựng lõi và hàm chạy lõi.
- **Cân bằng tham số** theo cách của bài báo Mamba: 2 block Mamba ≈ 1 layer Transformer. Transformer 4 layer, d_model 384 (**7.186.944** tham số); Mamba 8 block, d_model 368 (**7.199.552** tham số), lệch +0,18% (kiểm tra bởi `tests/test_models.py::test_param_balance`).
- **Cùng dữ liệu và ngân sách huấn luyện**: cùng 200 triệu ký tự huấn luyện (≈ 4 lượt qua tập 50 triệu ký tự), cùng số ký tự mỗi bước (32.768 ký tự; batch = 32.768 / L chuỗi, nên ở mọi L mỗi bước mô hình thấy cùng lượng văn bản), cùng 6.103 bước.
- **Cùng tối ưu**: AdamW, lr 1e-3, β = (0,9; 0,95), weight decay 0,1 (không áp cho tham số chuẩn hóa, bias, A_log, D), khởi động tuyến tính 2% số bước rồi giảm cosine về 10% lr, cắt gradient 1,0.
- **Cùng độ chính xác số và phần cứng**: fp16 (autocast + GradScaler), GPU Tesla T4 trên Kaggle, môi trường cố định (torch 2.11.0, CUDA 13.0).
- **Cùng giao diện sinh từng bước** cho bàn phím: `init_state`, `step`, `prefill`, `state_nbytes`, `reorder_state` (mục 3.2.4, 3.3.4), và cùng hàm gợi ý, cùng cấu hình beam search.

## 3.2. Mô hình Mamba

### 3.2.1. Kiến trúc

Lõi gồm 8 block giống nhau, mỗi block theo kiểu chuẩn hóa trước (pre-norm) với một kết nối tắt:

```
h ← h + MambaMixer(RMSNorm(h))
```

Dòng residual giữ ở fp32 kể cả khi tính fp16 (`residual_in_fp32`). Bên trong mixer (Gu & Dao, 2023), với đầu vào `u_t ∈ ℝ^{368}`:

1. **Chiếu vào và tách nhánh**: `[x_t, z_t] = W_in u_t`, mỗi nhánh rộng `d_inner = 2 × 368 = 736`.
2. **Tích chập nhân quả theo từng kênh** (độ rộng `d_conv = 4`) trên `x`, rồi SiLU: mỗi kênh nhìn 4 ký tự gần nhất.
3. **Tham số phụ thuộc đầu vào (tính chọn lọc)**: từ `x_t` sinh `Δ_t = softplus(W_Δ · W_r x_t + b_Δ)` (qua hạng thấp `dt_rank = ⌈368/16⌉ = 23`), `B_t`, `C_t ∈ ℝ^{16}`.
4. **SSM rời rạc hóa** với ma trận đường chéo `A = −exp(A_log)` (`d_state = 16` cho mỗi kênh):
   `h_t = exp(Δ_t A) ⊙ h_{t−1} + Δ_t B_t x_t`,  `y_t = C_t h_t + D ⊙ x_t`.
5. **Cổng và chiếu ra**: `out_t = W_out (y_t ⊙ SiLU(z_t))`.

Điểm khác cốt lõi với SSM cũ là `Δ_t, B_t, C_t` phụ thuộc vào ký tự hiện tại: mô hình tự quyết định giữ hay quên thông tin trong trạng thái `h_t`. Bước `Δ_t` lớn làm `exp(Δ_t A)` nhỏ, tức "quên" quá khứ và ghi đè bằng ký tự mới; `Δ_t` nhỏ thì giữ trạng thái gần như nguyên vẹn.

**Bảng 3.1.** Phân bổ 7.199.552 tham số của Mamba

| Thành phần | Số tham số | Tỷ lệ |
|---|---|---|
| Chiếu vào `in_proj` (368 → 2 × 736) × 8 | 4.333.568 | 60,2% |
| Chiếu ra `out_proj` (736 → 368) × 8 | 2.166.784 | 30,1% |
| `x_proj` (sinh Δ hạng thấp, B, C) × 8 | 323.840 | 4,5% |
| `dt_proj` (trọng số + bias) × 8 | 141.312 | 2,0% |
| Embedding (dùng chung với lớp đầu ra) | 101.200 | 1,4% |
| `A_log` (736 × 16) × 8 | 94.208 | 1,3% |
| Tích chập (trọng số + bias) × 8 | 29.440 | 0,4% |
| `D`, RMSNorm | 9.200 | 0,1% |

Hơn 90% tham số nằm ở hai phép chiếu tuyến tính; phần SSM thật sự (`A_log`, `D`, `Δ`) rất nhỏ.

### 3.2.2. Cài đặt

- **Backend `cuda`** (quyết định Q7): dùng lớp `Mamba` của thư viện `mamba-ssm` 2.3.2.post1 cùng `causal-conv1d` 1.7.0, với kernel CUDA cho phép quét song song (selective scan) khi huấn luyện. Thư viện không có bản dựng sẵn cho torch 2.11 + CUDA 13.0 nên nhóm tự build trên Kaggle và lưu wheel ở Dataset `mamba-btl-wheels`. Mọi số đo tốc độ, bộ nhớ dùng backend này.
- **Backend `torch`** (dự phòng, `TorchMambaMixer`): viết lại bằng PyTorch thuần theo hàm tham chiếu `selective_scan_ref` của `mamba-ssm`, quét tuần tự từng bước. Cùng tên và kích thước tham số nên dùng lẫn checkpoint được. Dùng để chạy test trên CPU, để đo cho Câu hỏi 3 trên CPU và chạy demo (kernel của `mamba-ssm` chỉ chạy trên GPU); không dùng cho số đo tốc độ trên GPU. Nhược điểm: `prefill` quét tuần tự nên nạp sẵn văn bản dài trên CPU chậm (mục 4.5.4).
- **Khởi tạo** theo `mamba-ssm`: `Δ` khởi tạo log-đều trong [0,001; 0,1]; `A_log = log(1…16)`; `D = 1`; trọng số `out_proj` chia `√n_layer`. `A_log` và `D` không chịu weight decay.

### 3.2.3. Kiểm chứng

- Kernel CUDA khớp hàm tham chiếu: `selective_scan_fn` lệch `selective_scan_ref` 6,5·10⁻⁵ (Q7); toàn mô hình backend `cuda` khớp backend `torch` với sai số ≤ 2·10⁻³ (`test_mamba_cuda_matches_torch_backend`).
- Tính nhân quả: thay đổi ký tự ở vị trí t không làm đổi đầu ra ở vị trí trước t (`test_causal`).
- Sinh từng bước khớp chạy cả chuỗi (mục 3.2.4).

### 3.2.4. Sinh từng ký tự cho bàn phím

Khi người dùng gõ, mô hình cập nhật trạng thái theo từng ký tự thay vì chạy lại toàn bộ văn bản. Trạng thái của Mamba gồm, cho mỗi block:

- `conv_state` (`d_inner × d_conv` = 736 × 4): 4 giá trị đầu vào gần nhất của tích chập;
- `ssm_state` (`d_inner × d_state` = 736 × 16): trạng thái ẩn `h_t`.

Tổng **8 × 736 × (16 + 4) × 2 byte = 235.520 byte ≈ 0,22 MB ở fp16, cố định bất kể đã gõ bao nhiêu ký tự** — bằng KV cache của Transformer khi mới có khoảng 38 ký tự. Với `mamba-ssm`, `step` dùng kernel cập nhật trạng thái một bước; `prefill` (nạp sẵn văn bản đã gõ) chạy forward cả đoạn một lần và lấy trạng thái cuối do kernel ghi ra. `step` trả trạng thái mới, không sửa trạng thái cũ (thư viện cập nhật tại chỗ nên được sao chép trước), để beam search nhân bản và chọn lại nhánh an toàn.

Kiểm chứng (`tests/test_step.py`, `tests/test_mamba_step.py`): logit từ `step()` ở mọi vị trí bằng logit chạy `forward` cả chuỗi (sai số ≤ 10⁻³); `prefill` nhanh bằng lặp `step()`; nạp hai lần nối tiếp bằng nạp một lần; kích thước trạng thái đúng công thức.

### 3.2.5. Hành vi huấn luyện

**Bảng 3.2.** Mamba — 5 lượt huấn luyện đầy đủ (200 triệu ký tự, T4)

| L | Seed | Val BPC tốt nhất | Val − train (bit) | Ký tự/giây | Giờ GPU |
|---|---|---|---|---|---|
| 256 | 0 | 1,7151 | 0,24 | 67.918 | 0,83 |
| 1.024 | 0 / 1 / 2 | 1,6786 / 1,6742 / 1,6716 | 0,23 / 0,21 / 0,20 | 73–87 nghìn | 0,64–0,77 |
| 4.096 | 0 | 1,6566 | 0,14 | 77.824 | 0,72 |

Cả 5 lượt hội tụ ổn định, không có NaN, tốc độ lệch số đo `bench.py` dưới 20% (Bảng 1, `figures/runs_summary.md`). Tại L = 1.024, val BPC qua 3 seed là 1,6748 ± 0,0035 — dao động giữa các seed rất nhỏ. Tốc độ huấn luyện của Mamba gần như không đổi theo L (bench: 65,6 → 73,8 → 79,9 nghìn ký tự/giây ở L = 256 → 1.024 → 4.096), đúng với chi phí tuyến tính theo độ dài chuỗi. Khoảng cách val − train khá lớn ở L ngắn (0,24 bit ở L = 256) cho thấy mô hình bắt đầu khớp quá mức sau khoảng 4 lượt qua dữ liệu.

## 3.3. Mô hình Transformer

### 3.3.1. Kiến trúc

Transformer chỉ có bộ giải mã (kiểu GPT), 4 layer, d_model 384, 6 đầu attention (mỗi đầu 64 chiều). Mỗi layer theo kiểu pre-norm, dùng cùng RMSNorm với Mamba:

```
h ← h + Attention(RMSNorm(h))
h ← h + MLP(RMSNorm(h))          MLP: Linear(384 → 1.536) → GELU → Linear(1.536 → 384)
```

Không dùng bias. Attention nhân quả `softmax(QKᵀ/√64)V`, mỗi vị trí chỉ nhìn các vị trí trước nó.

**Mã hóa vị trí RoPE** (Su và cộng sự, 2021) thay cho embedding vị trí học được: `q` và `k` được xoay theo vị trí tuyệt đối với cơ số 10.000, nên tích `q·k` chỉ phụ thuộc khoảng cách tương đối. Không có bảng embedding vị trí gắn với độ dài huấn luyện, nên mô hình **chạy được** trên chuỗi dài hơn L lúc huấn luyện — cần cho phép đo cho Câu hỏi 3 tới 8.192 ký tự. Nhưng chạy được không có nghĩa là dùng được: thí nghiệm ngoại suy (mục 4.6.2) cho thấy chỉ cần ngữ cảnh dài gấp đôi L, Top-3 của Transformer rơi từ 60% xuống 16%.

**Bảng 3.3.** Phân bổ 7.186.944 tham số của Transformer

| Thành phần | Số tham số | Tỷ lệ |
|---|---|---|
| MLP (`fc1` + `fc2`) × 4 | 4.718.592 | 65,7% |
| Attention: `qkv` (384 → 3 × 384) × 4 | 1.769.472 | 24,6% |
| Attention: chiếu ra `proj` × 4 | 589.824 | 8,2% |
| Embedding (dùng chung với lớp đầu ra) | 105.600 | 1,5% |
| RMSNorm | 3.456 | 0,05% |

### 3.3.2. Cài đặt

- Attention dùng `F.scaled_dot_product_attention(q, k, v, is_causal=True)` của PyTorch, không tự tạo mặt nạ. Trên GPU ép backend **memory-efficient attention** (`attn_backend: efficient`): bộ nhớ attention tuyến tính theo L thay vì bậc hai, nên L = 4.096 chạy với cùng ~2,7 GB như L = 256. T4 không hỗ trợ FlashAttention 2.
- Khởi tạo kiểu GPT-2: các lớp tuyến tính N(0; 0,02); hai phép chiếu về dòng residual (`proj`, `fc2`) N(0; 0,02/√(2·n_layer)).

### 3.3.3. Kiểm chứng

- Attention của PyTorch khớp attention viết tường minh có mặt nạ (`test_transformer_sdpa_matches_explicit_attention`); tính nhân quả (`test_causal`).
- Sinh từng bước khớp chạy cả chuỗi (mục 3.3.4), kể cả khi chuỗi dài hơn L lúc huấn luyện (`test_longer_than_training_length`).

### 3.3.4. Sinh từng ký tự: KV cache

Trạng thái của Transformer là **KV cache**: với mỗi layer, `k` và `v` (đã xoay RoPE) của mọi ký tự đã gõ, cùng vị trí hiện tại `pos`. Mỗi ký tự mới:

1. tính `q, k, v` của ký tự đó, xoay RoPE theo vị trí tuyệt đối `pos` (không phải 0);
2. nối `k, v` vào cache;
3. cho một truy vấn `q` nhìn toàn bộ cache. Ở bước này **không** dùng `is_causal` (với một truy vấn, cờ này sẽ che sai, chỉ giữ vị trí đầu).

Cache lớn dần: **2 × 4 layer × 384 × 2 byte = 6 KB mỗi ký tự ở fp16** (12 KB ở fp32), tức 6 MB cho 1.024 ký tự và 48 MB cho 8.192 ký tự. Đây là điểm đối lập trực tiếp với trạng thái cố định 0,22 MB của Mamba (Câu hỏi 3). `prefill` chạy forward cả đoạn một lần và giữ `k, v` từng layer làm cache; `step` trả cache mới, không sửa cache cũ.

Kiểm chứng (`tests/test_step.py`, `tests/test_transformer_step.py`): logit từ `step()` bằng logit chạy cả chuỗi (≤ 10⁻³); `prefill` nhanh bằng lặp `step()`; kích thước cache đúng công thức.

### 3.3.5. Hành vi huấn luyện

**Bảng 3.4.** Transformer — 5 lượt huấn luyện đầy đủ (200 triệu ký tự, T4)

| L | Seed | Val BPC tốt nhất | Val − train (bit) | Ký tự/giây | Giờ GPU |
|---|---|---|---|---|---|
| 256 | 0 | 1,6863 | 0,16 | 132.129 | 0,43 |
| 1.024 | 0 / 1 / 2 | 1,5980 / 1,5669 / 1,5807 | 0,12 / 0,10 / 0,10 | 112–126 nghìn | 0,45–0,50 |
| 4.096 | 0 | 1,5527 | 0,01 | 81.776 | 0,69 |

Cả 5 lượt hội tụ ổn định. Tại L = 1.024, val BPC qua 3 seed là 1,5819 ± 0,0156. Khác Mamba, tốc độ huấn luyện giảm rõ khi L tăng (bench: 138,5 → 119,8 → 80,8 nghìn ký tự/giây ở L = 256 → 1.024 → 4.096) do chi phí attention tăng theo độ dài chuỗi. Val BPC vẫn còn giảm ở 1.000 bước cuối (0,02 bit) nên mô hình chưa bão hòa hẳn ở ngân sách 200 triệu ký tự (quyết định Q10); độ nhạy theo ngân sách được kiểm tra ở mục 4.6.4. Khoảng cách val − train giảm khi L tăng, gần bằng 0 ở L = 4.096.

## 3.4. Tóm tắt khác biệt

**Bảng 3.5.** Hai mô hình theo các tiêu chí của đề bài

| Tiêu chí | Mamba | Transformer |
|---|---|---|
| Lõi | 8 block selective SSM | 4 layer attention + MLP, RoPE |
| d_model / tham số | 368 / 7,20M | 384 / 7,19M |
| Chi phí huấn luyện theo độ dài chuỗi L | Tuyến tính O(L) | Bậc hai O(L²) ở attention |
| Trạng thái khi sinh (fp16) | Cố định 0,22 MB | KV cache 6 KB × số ký tự đã gõ |
| Chi phí mỗi ký tự mới khi sinh | Hằng số | Tăng theo số ký tự đã gõ (truy vấn nhìn toàn bộ cache) |
| Thư viện | `mamba-ssm` (kernel CUDA, tự build) | PyTorch `scaled_dot_product_attention` |
| Tốc độ huấn luyện đo được trên T4 (bench) | 65,6 → 79,9 nghìn ký tự/s (L 256 → 4.096) | 138,5 → 80,8 nghìn ký tự/s (L 256 → 4.096) |

Hai đường tốc độ gặp nhau ở L ≈ 4.096 (tỷ lệ Mamba/Transformer 0,99); ở L = 8.192 và 16.384 (bench khám phá), Mamba nhanh hơn 1,42 và 2,45 lần. Ở L ngắn, Transformer nhanh hơn vì attention của PyTorch được tối ưu tốt cho chuỗi ngắn, còn mỗi block Mamba gọi nhiều kernel nhỏ. Chi tiết Câu hỏi 2 ở Chương 4.

## Tài liệu trích dẫn trong chương
- Gu, A., & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. arXiv:2312.00752.
- Su, J. và cộng sự (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv:2104.09864.
- Thư viện `state-spaces/mamba` (`mamba-ssm`), `Dao-AILab/causal-conv1d`. Xem `docs/references.md`.
