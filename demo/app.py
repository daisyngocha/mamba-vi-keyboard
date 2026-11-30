"""Demo bàn phím gợi ý từ: Mamba và Transformer song song. Owner: ĐG (Ngô Thị Thanh Hằng). Tuần 3.

Đặc tả — Mô tả bài toán mục 5: một ô nhập văn bản; sau mỗi lần gõ, hiện song song 3 gợi ý của Mamba và 3 gợi ý của
Transformer kèm thời gian phản hồi (ms); bấm vào gợi ý để chèn từ.

Chạy (thư mục gốc repo, CPU là đủ; Mamba tự dùng backend torch khi không có GPU):
    pip install torch numpy pyyaml gradio
    python -m demo.app                                    # checkpoint mặc định theo Q15
    python -m demo.app --mamba checkpoints/mamba_L1024_s0/ckpt_latest.pt --transformer ...
    python -m demo.app --share                            # trên Kaggle: tạo link công khai tạm thời

Khung 30/11 — còn cho tuần 3: giữ TypingContext giữa các lần gõ (hiện mỗi lần gõ nạp lại tối đa l_ctx ký tự, nên ms
gồm cả thời gian nạp, chưa phải số đo RQ3); tests/test_demo.py; video 30–45 giây.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import gradio as gr
import torch

from evaluate.common import is_letter, load_run
from evaluate.suggest import suggest

DEFAULT_CKPT = {"Mamba": "checkpoints/mamba_L1024_s2/ckpt_latest.pt",          # Q15 (đề xuất): val BPC tốt nhất L1024
                "Transformer": "checkpoints/transformer_L1024_s1/ckpt_latest.pt"}
L_CTX = 1024   # model chỉ nhìn 1.024 ký tự cuối, đúng L lúc huấn luyện
K = 3


# ---------- logic thuần (không phụ thuộc Gradio) — viết test cho phần này ----------
def word_prefix(text: str) -> str:
    """Phần từ đang gõ dở = các chữ cái liên tiếp ở cuối văn bản ('' nếu vừa gõ dấu cách -> chức năng (b))."""
    i = len(text)
    while i > 0 and is_letter(text[i - 1]):
        i -= 1
    return text[i:]


def insert_word(text: str, word: str) -> str:
    """Chèn từ được chọn: (a) thay phần từ đang gõ dở, (b) nối vào sau dấu cách; luôn thêm 1 dấu cách sau từ."""
    if not word:
        return text
    prefix = word_prefix(text)
    return text[: len(text) - len(prefix)] + word + " "


# ---------- model ----------
def load_models(paths: dict[str, str]) -> dict:
    device = torch.device("cpu")
    models = {}
    for name, p in paths.items():
        if not Path(p).is_file():
            raise SystemExit(f"Không thấy checkpoint {name}: {p}")
        m, v, info = load_run(p, device)
        print(f"{name:12s} {info['run_name']} step {info['step']} backend {info['backend']} "
              f"{m.num_params() / 1e6:.2f}M tham số", flush=True)
        models[name] = (m, v, info)
    return models


def run_suggest(model, vocab, text: str) -> tuple[list[str], float]:
    if not text:
        return [""] * K, 0.0
    t0 = time.perf_counter()
    with torch.inference_mode():
        words = suggest(model, vocab, text, k=K, l_ctx=L_CTX)
    ms = (time.perf_counter() - t0) * 1000
    return (list(words) + [""] * K)[:K], ms


# ---------- giao diện ----------
def build_ui(models: dict) -> gr.Blocks:
    names = list(models)

    def on_change(text):
        outs = []
        for name in names:
            m, v, _ = models[name]
            words, ms = run_suggest(m, v, text)
            outs += [gr.update(value=w, visible=bool(w)) for w in words]
            outs.append(f"**{name}** · {ms:.0f} ms")
        mode = "(a) hoàn thành từ đang gõ" if word_prefix(text) else "(b) gợi ý từ tiếp theo"
        return outs + [f"Chế độ: {mode} · {len(text)} ký tự đã gõ"]

    with gr.Blocks(title="Bàn phím gợi ý từ tiếng Việt — Mamba vs Transformer") as ui:
        gr.Markdown("## Bàn phím gợi ý từ tiếng Việt — Mamba vs Transformer\n"
                    "Gõ vào ô dưới; bấm một gợi ý để chèn từ.")
        box = gr.Textbox(label="Văn bản", lines=4, placeholder="Hôm nay trời đ")
        status = gr.Markdown()
        outputs, buttons = [], []
        for name in names:
            with gr.Row():
                label = gr.Markdown(f"**{name}**")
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
    ap.add_argument("--threads", type=int, default=None, help="số luồng CPU (mặc định của torch)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    models = load_models({"Mamba": args.mamba, "Transformer": args.transformer})
    build_ui(models).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
