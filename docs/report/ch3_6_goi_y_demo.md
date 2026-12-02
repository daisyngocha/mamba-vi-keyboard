# Chương 3 (tiếp). Sinh gợi ý top-3 và demo bàn phím

> **Bản nháp 01/12** (Thanh Hằng review). Mục 3.6–3.7 theo đánh số file Word `Mamba_BaoCao_TongHop_v1.docx`. Code:
> `evaluate/suggest.py`, `evaluate/common.py` (`TypingContext`), `demo/live.py`, `demo/app.py`; đặc tả `docs/eval_spec.md`
> mục 0, 2. Kiểm chứng: `tests/test_suggest.py`, `tests/test_demo.py`.

## 3.6. Sinh gợi ý top-3

Mô hình mức ký tự chỉ cho biết phân phối của ký tự kế tiếp. Để có 3 từ gợi ý, hàm `suggest` sinh tiếp từng ký tự bằng beam search cho tới khi từ kết thúc, rồi chọn 3 từ có điểm cao nhất. Hai mô hình dùng chung đúng một hàm gợi ý, chỉ khác phần cập nhật trạng thái (`step`).

### 3.6.1. Xác định chức năng và phần từ đã gõ

"Từ" là chuỗi chữ cái liên tiếp; mọi ký tự khác (khoảng trắng, dấu câu, chữ số, `<unk>`, `<doc>`) là ký tự kết thúc từ. Từ văn bản đã gõ (đã chuẩn hóa NFC, giữ chữ hoa):

- **Chức năng (a), hoàn thành từ:** văn bản kết thúc giữa một từ. Phần chữ cái cuối là **tiền tố** (ví dụ "đ" trong "Hôm nay trời đ"); ứng viên = tiền tố + phần sinh thêm, phần sinh thêm có thể rỗng nếu tiền tố đã là một từ.
- **Chức năng (b), từ tiếp theo:** văn bản kết thúc bằng ký tự kết thúc từ; tiền tố rỗng, ứng viên phải có ít nhất một chữ cái.

### 3.6.2. Điểm của một từ ứng viên

Với văn bản đã gõ `x` và ứng viên `w` = tiền tố + `c_1 … c_m` (m ký tự sinh thêm):

```latex
\mathrm{score}(w) = \sum_{j=1}^{m} \log p(c_j \mid x, c_{<j}) + \log p(\text{kết thúc} \mid x, c_{1..m})
```

trong đó p(kết thúc) là tổng xác suất của mọi ký tự không phải chữ cái. Hạng tử kết thúc từ là cần thiết: thiếu nó, beam search luôn ưu tiên chuỗi ngắn và trả về các "từ" cụt (ví dụ "đ" hay "đẹ" thay vì "đẹp").

### 3.6.3. Beam search

1. Thêm tiền tố làm ứng viên (chỉ ở chức năng a) với điểm = log p(kết thúc).
2. Từ trạng thái sau văn bản đã gõ, mở rộng 5 chữ cái có xác suất cao nhất thành 5 nhánh.
3. Mỗi bước: với mọi nhánh, ghi nhận ứng viên "dừng ở đây" (điểm nhánh + log p(kết thúc)); mở rộng mọi nhánh bằng mọi chữ cái, giữ 5 nhánh điểm cao nhất; cập nhật trạng thái các nhánh bằng một lần `step` cho cả lô 5 nhánh (`reorder_state` chọn lại trạng thái theo nhánh cha).
4. Dừng khi đủ 10 ký tự, hoặc **dừng sớm** khi điểm tốt nhất trong các nhánh đang mở đã thấp hơn ứng viên thứ 3. Vì log-xác suất luôn âm, mở rộng thêm chỉ làm điểm giảm, nên dừng sớm không làm đổi kết quả.
5. Trả 3 ứng viên khác nhau có điểm cao nhất (hòa điểm thì theo thứ tự từ điển).

Cấu hình cố định cho mọi thí nghiệm: beam 5, tối đa 10 ký tự mỗi từ, 3 gợi ý (`eval_spec` mục 0). Chỉ mở rộng bằng chữ cái nên số nhánh ứng viên mỗi bước là 5 × (số chữ cái trong từ vựng).

**Kiểm chứng.** `tests/test_suggest.py` dùng mô hình nhỏ khởi tạo ngẫu nhiên với từ vựng 2 chữ cái, liệt kê vét cạn mọi từ dài tới 3 ký tự sinh thêm và tính điểm đúng theo công thức trên. Với beam đủ rộng để không cắt nhánh nào (8 nhánh), beam search cho đúng 3 gợi ý và đúng điểm (sai số ≤ 10⁻³) ở cả hai mô hình, cả hai chức năng — tức cách tính điểm, hạng tử kết thúc và dừng sớm đều đúng. Với cấu hình thật (beam 5, từ vựng 275 ký tự), beam search là một phép xấp xỉ: có thể bỏ sót từ mà vài ký tự đầu có xác suất thấp.

### 3.6.4. Ngữ cảnh khi gợi ý

Mô hình nhìn tối đa `l_ctx` ký tự cuối của văn bản đã gõ; khi chấm điểm, `l_ctx` = L lúc huấn luyện. `TypingContext` giữ trạng thái của văn bản đã gõ:

- Khi văn bản còn vừa `l_ctx`: mỗi ký tự gõ thêm chỉ chạy một `step`, không chạy lại cả chuỗi.
- Khi văn bản dài hơn `l_ctx`: cửa sổ trượt theo mỗi ký tự, trạng thái cũ không dùng lại được, nên nạp lại `l_ctx` ký tự cuối bằng `prefill` (chạy cả đoạn một lần).
- Văn bản rỗng: ngữ cảnh là ký tự `<doc>` (đầu bài viết), như lúc huấn luyện.

Beam search nhân trạng thái thành 5 nhánh. Với Mamba, mỗi nhánh là một trạng thái cố định 0,22 MB (fp16); với Transformer, mỗi nhánh là một bản KV cache dài bằng văn bản đã gõ, và cách cài đặt hiện tại chép lại cache ở mỗi bước beam. Đây là nguồn chính của chênh lệch độ trễ khi văn bản dài (mục 4.5.2).

## 3.7. Demo bàn phím

Demo minh họa Câu hỏi 3 bằng một bàn phím chạy thật: một ô nhập văn bản; sau mỗi lần gõ, giao diện hiện song song 3 gợi ý của Mamba và 3 gợi ý của Transformer kèm thời gian phản hồi; bấm một gợi ý để chèn từ. Demo viết bằng Gradio, chạy trên CPU (mặc định 1 luồng, như điều kiện đo cho Câu hỏi 3), dùng checkpoint có val BPC tốt nhất của mỗi mô hình ở L = 1.024 (Q15).

### 3.7.1. Thiết kế

```
Người dùng gõ ──► app.py (Gradio) ──► LiveContext (Mamba) ──► 3 gợi ý + ms
                         │              LiveContext (Transformer) ──► 3 gợi ý + ms
                         └──◄── bấm gợi ý: insert_word() chèn từ vào ô văn bản
```

- **`demo/live.py`** (không phụ thuộc Gradio, để kiểm thử được): `LiveContext` giữ trạng thái giữa các lần gõ; `insert_word` chèn từ: chức năng (a) thay phần từ đang gõ dở, chức năng (b) nối vào sau dấu cách; luôn thêm một dấu cách sau từ.
- **`demo/app.py`**: giao diện, nạp 2 checkpoint lên CPU. Mamba chạy backend `torch` (kernel của `mamba-ssm` chỉ có trên GPU), cùng trọng số với lúc huấn luyện.

### 3.7.2. Giữ ngữ cảnh khi người dùng sửa văn bản

Khi gõ thật, người dùng không chỉ gõ thêm vào cuối: Backspace, dán cả đoạn, sửa giữa văn bản, và đặc biệt bộ gõ tiếng Việt Telex/VNI **sửa ký tự cuối** thay vì thêm ký tự (gõ "dd" thì "d" đổi thành "đ"; gõ "as" thì "a" đổi thành "á"). Nếu mỗi lần như vậy đều nạp lại cả văn bản, độ trễ hiển thị không còn là độ trễ một phím gõ.

`LiveContext` giữ lại trạng thái sau mỗi ký tự cho 8 ký tự gần nhất. Mỗi lần văn bản thay đổi:

1. Tìm phần đầu chung giữa văn bản cũ và mới.
2. Quay lui về trạng thái đã lưu gần nhất nằm trong phần đầu chung.
3. Chỉ chạy `step` cho phần mới.

Nhờ vậy, gõ thêm hoặc sửa ký tự cuối kiểu Telex chỉ tốn 1–2 bước. Khi dán đoạn dài (trên 64 ký tự), sửa xa hơn 8 ký tự, hoặc khi cửa sổ ngữ cảnh trượt, `LiveContext` nạp lại bằng `prefill`. `step` của cả hai mô hình trả trạng thái mới, không sửa trạng thái cũ, nên các trạng thái đã lưu luôn hợp lệ.

### 3.7.3. Ngữ cảnh của từng mô hình trong demo

- **Mamba giữ toàn bộ văn bản đã gõ** trong trạng thái cố định: mỗi phím chỉ một `step` bất kể văn bản dài bao nhiêu. Lựa chọn này dựa trên kết quả ngoại suy (mục 4.6.2): Mamba giữ nguyên độ chính xác khi ngữ cảnh dài gấp 4 lần L.
- **Transformer chỉ nhìn 1.024 ký tự cuối** (= L): vượt L thì độ chính xác sụp đổ (mục 4.6.2). Khi văn bản dài hơn 1.024 ký tự, mỗi phím phải nạp lại cả cửa sổ.

Hai lựa chọn này là cách mỗi mô hình sẽ được dùng trên một bàn phím thật, nên demo phản ánh đúng chi phí thực tế. Có thể cho Mamba cũng chỉ nhìn 1.024 ký tự cuối (giống hệt lúc chấm Top-k) bằng tham số `--mamba_ctx 1024`.

Mỗi mô hình hiển thị: thời gian một phím (tách phần cập nhật ngữ cảnh và phần sinh gợi ý), phạm vi ngữ cảnh đang dùng, và dung lượng trạng thái (KV cache hay trạng thái SSM).

### 3.7.4. Kiểm chứng

`tests/test_demo.py` (14 test) kiểm tra:

- `insert_word` ở cả hai chức năng và sau dấu câu.
- `LiveContext` cho **đúng cùng gợi ý** với việc tính lại từ đầu bằng `suggest()` qua một chuỗi thao tác: gõ thêm, sửa ký tự cuối kiểu Telex, thêm dấu thanh, Backspace, xóa nhiều ký tự, dán đoạn dài, sửa giữa văn bản, xóa hết; cho cả hai mô hình, với ngữ cảnh không giới hạn và giới hạn 16 ký tự (cửa sổ trượt).
- Gõ thêm và sửa ký tự cuối chỉ chạy `step`, không nạp lại cả chuỗi.
- Trạng thái Mamba có dung lượng không đổi, KV cache Transformer tăng theo văn bản.

Chạy thử với checkpoint thật trên CPU 1 luồng: gõ từng ký tự một câu 59 ký tự, gợi ý cuối khớp với `suggest()` tính lại từ đầu ở cả hai mô hình. Kết quả đo ở mục 4.9.

**Cách chạy:** từ thư mục gốc repo, `pip install torch numpy pyyaml gradio`, đặt 2 checkpoint vào `checkpoints/<lượt>/ckpt_latest.pt`, chạy `python -m demo.app` rồi mở `http://127.0.0.1:7860`.
