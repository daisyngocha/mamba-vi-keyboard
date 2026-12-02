"""Demo bàn phím gợi ý từ: Mamba và Transformer song song. Owner: ĐG (Ngô Thị Thanh Hằng). Tuần 3.

Đặc tả — Mô tả bài toán mục 5: một ô nhập văn bản; sau mỗi lần gõ, hiện song song 3 gợi ý của Mamba và 3 gợi ý của
Transformer kèm thời gian phản hồi (ms); bấm vào gợi ý để chèn từ.

Chạy (thư mục gốc repo, CPU là đủ; Mamba tự dùng backend torch khi không có GPU):
    pip install torch numpy pyyaml gradio
    python -m demo.app                                    # checkpoint theo Q15, CPU 1 luồng như đo cho Câu hỏi 3
    python -m demo.app --threads 4                        # nhanh hơn trên laptop nhiều nhân
    python -m demo.app --mamba_ctx 1024                   # Mamba cũng chỉ nhìn 1.024 ký tự cuối (như lúc chấm Top-k)
    python -m demo.app --share                            # trên Kaggle: tạo link công khai tạm thời

Mỗi model giữ ngữ cảnh giữa các lần gõ (demo/live.py): gõ thêm 1 ký tự chỉ tốn 1 step, Backspace / Telex quay lui vài
ký tự, nên số ms hiển thị là độ trễ 1 phím như Câu hỏi 3 (step + 3 gợi ý). Ngữ cảnh mặc định: Mamba giữ toàn bộ văn bản trong
trạng thái cố định; Transformer nhìn 1.024 ký tự cuối (vượt L thì hỏng, Hình 5) — văn bản dài hơn thì mỗi phím phải nạp
lại cả cửa sổ.
"""
from __future__ import annotations

import argparse
import threading
from pathlib import Path

import gradio as gr
import torch

from demo.live import LiveContext, insert_word, word_prefix
from evaluate.common import load_run

DEFAULT_CKPT = {"Mamba": "checkpoints/mamba_L1024_s2/ckpt_latest.pt",          # Q15: val BPC tốt nhất ở L = 1.024
                "Transformer": "checkpoints/transformer_L1024_s1/ckpt_latest.pt"}
K = 3


def vn(x: float, nd: int = 0) -> str:
    return f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def load_models(paths: dict[str, str], ctx: dict[str, int | None]) -> dict[str, LiveContext]:
    device = torch.device("cpu")
    live = {}
    for name, p in paths.items():
        if not Path(p).is_file():
            raise SystemExit(f"Không thấy checkpoint {name}: {p}")
        m, v, info = load_run(p, device)
        m.eval()
        print(f"{name:12s} {info['run_name']} step {info['step']} backend {info['backend']} "
              f"{m.num_params() / 1e6:.2f}M tham số · ngữ cảnh {ctx[name] or 'toàn bộ'}", flush=True)
        live[name] = LiveContext(m, v, l_ctx=ctx[name])
    return live


def status_line(name: str, ctx: LiveContext, r: dict) -> str:
    if not r["n_chars"]:
        return f"**{name}**"
    if not ctx.l_ctx:
        scope = f"toàn bộ {vn(r['n_chars'])} ký tự"
    elif r["n_chars"] > ctx.l_ctx:
        scope = f"{vn(ctx.l_ctx)} ký tự cuối (cửa sổ trượt)"
    else:
        scope = f"{vn(r['n_chars'])} ký tự (tối đa {vn(ctx.l_ctx)} ký tự cuối)"
    return (f"**{name}** · **{vn(r['total_ms'])} ms** ({r['op']} {vn(r['update_ms'])} ms + gợi ý {vn(r['suggest_ms'])} ms)"
            f" · ngữ cảnh: {scope} · state {vn(r['state_mb'], 2)} MB")


def build_ui(live: dict[str, LiveContext]) -> gr.Blocks:
    names = list(live)
    lock = threading.Lock()        # 1 người dùng; tránh 2 sự kiện cùng sửa state

    def on_change(text):
        outs = []
        with lock:
            for name in names:
                r = live[name].type_and_suggest(text, K)
                words = (r["words"] + [""] * K)[:K]
                outs += [gr.update(value=w, visible=bool(w)) for w in words]
                outs.append(status_line(name, live[name], r))
        mode = "(a) hoàn thành từ đang gõ" if word_prefix(text) else "(b) gợi ý từ tiếp theo"
        return outs + [f"Chế độ: {mode} · {vn(len(text))} ký tự đã gõ"]

    with gr.Blocks(title="Bàn phím gợi ý từ tiếng Việt — Mamba vs Transformer") as ui:
        gr.Markdown("## Bàn phím gợi ý từ tiếng Việt — Mamba vs Transformer\n"
                    "Gõ vào ô dưới; bấm một gợi ý để chèn từ. Số ms = độ trễ 1 phím gõ (cập nhật ngữ cảnh + 3 gợi ý), CPU.")
        box = gr.Textbox(label="Văn bản", lines=4, placeholder="Hôm nay trời đ")
        status = gr.Markdown()
        outputs, buttons = [], []
        for name in names:
            with gr.Row():
                label = gr.Markdown(f"**{name}**")
            with gr.Row():
                btns = [gr.Button("", visible=False, size="sm") for _ in range(K)]
            buttons += btns
            outputs += btns + [label]
        outputs.append(status)

        box.change(on_change, inputs=box, outputs=outputs, trigger_mode="always_last")
        for b in buttons:
            b.click(insert_word, inputs=[box, b], outputs=box)
    return ui


def main():
    ap = argparse.ArgumentParser(description="Demo bàn phím gợi ý từ (Mamba vs Transformer)")
    ap.add_argument("--mamba", default=DEFAULT_CKPT["Mamba"])
    ap.add_argument("--transformer", default=DEFAULT_CKPT["Transformer"])
    ap.add_argument("--mamba_ctx", type=int, default=0, help="số ký tự cuối Mamba được nhìn (0 = toàn bộ văn bản)")
    ap.add_argument("--transformer_ctx", type=int, default=1024, help="số ký tự cuối Transformer được nhìn (= L)")
    ap.add_argument("--threads", type=int, default=1, help="số luồng CPU (1 = như đo cho Câu hỏi 3)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    live = load_models({"Mamba": args.mamba, "Transformer": args.transformer},
                       {"Mamba": args.mamba_ctx or None, "Transformer": args.transformer_ctx or None})
    build_ui(live).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
