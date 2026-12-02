"""Đo độ trễ 1 phím của demo (demo/live.py) cho Bảng 4.13 / mục 4.9 báo cáo. Owner: TN.

Hai tình huống, mỗi model dùng đúng LiveContext như demo/app.py (Mamba nhìn toàn bộ văn bản, Transformer 1.024 ký tự cuối):
  1. Gõ câu ngắn từng ký tự.
  2. Dán đoạn văn dài (~4.000 ký tự) rồi gõ tiếp từng ký tự.
Mỗi phím = cập nhật ngữ cảnh + 3 gợi ý (beam 5), như số ms hiển thị trong demo. Báo trung vị qua các phím, lặp --runs lần.

Chạy (thư mục gốc repo):
    python -m scripts.demo_latency                    # CPU 1 luồng như Câu hỏi 3, ghi figures/demo_latency.md
    python -m scripts.demo_latency --threads 4        # máy demo nhiều nhân
"""
from __future__ import annotations

import argparse
import platform
import re
import statistics
from pathlib import Path

import torch

from demo.app import DEFAULT_CKPT, load_models

SHORT = "Hôm nay trời đẹp, chúng tôi đi dạo quanh hồ Gươm vào buổi s"
TAIL = " Sau đó, nhóm tiếp tục thử nghiệm mô hình trên điện thoại"


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def paste_text(paths: list[str], n: int) -> str:
    """Văn xuôi tiếng Việt từ các file markdown của báo cáo: bỏ bảng, tiêu đề, ký hiệu markdown; cắt n ký tự."""
    lines = [l for p in paths for l in Path(p).read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.lstrip().startswith(("|", "#", ">", "!", "```", "-", "*["))]
    text = re.sub(r"[*_`\[\]]|\(\.\./[^)]*\)", "", " ".join(lines))
    text = re.sub(r"\s+", " ", text).strip()
    while len(text) < n:
        text += " " + text
    return text[:n].rsplit(" ", 1)[0] + " "


def type_chars(ctx, start: str, extra: str) -> list[dict]:
    out = []
    for i in range(1, len(extra) + 1):
        out.append(ctx.type_and_suggest(start + extra[:i]))
    return out


def vn(x: float, nd: int = 0) -> str:
    return f"{x:,.{nd}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--paste_files", nargs="+",
                    default=["docs/report/ch1_gioi_thieu.md", "docs/report/ch5_ket_luan.md"])
    ap.add_argument("--paste_chars", type=int, default=4000)
    ap.add_argument("--out", default="figures/demo_latency.md")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    long_text = paste_text(args.paste_files, args.paste_chars)
    rows = {}
    for run in range(args.runs):
        live = load_models(dict(DEFAULT_CKPT), {"Mamba": None, "Transformer": 1024})
        for name, ctx in live.items():
            short = type_chars(ctx, "", SHORT)
            paste = ctx.type_and_suggest(long_text)
            after = type_chars(ctx, long_text, TAIL)
            r = rows.setdefault(name, {"short": [], "paste": [], "after": [], "mb": 0.0, "n": 0})
            r["short"].append(statistics.median(x["total_ms"] for x in short[5:]))   # bỏ 5 phím đầu (khởi động)
            r["paste"].append(paste["total_ms"])
            r["after"].append(statistics.median(x["total_ms"] for x in after))
            r["mb"], r["n"] = after[-1]["state_mb"], after[-1]["n_chars"]
            print(f"run {run} {name:12s} câu ngắn {r['short'][-1]:.0f} ms · dán {r['paste'][-1]:.0f} ms · "
                  f"gõ tiếp {r['after'][-1]:.0f} ms · state {r['mb']:.2f} MB", flush=True)

    mean = lambda xs: sum(xs) / len(xs)
    lines = [
        "# Độ trễ demo (scripts/demo_latency.py)",
        "",
        f"CPU: {cpu_name()} · {args.threads} luồng · {platform.system()} · PyTorch {torch.__version__} · fp32 · "
        f"trung bình {args.runs} lần đo, mỗi lần lấy trung vị qua các phím.",
        f"Câu ngắn {len(SHORT)} ký tự; đoạn dán {vn(len(long_text))} ký tự (văn xuôi từ {', '.join(f'`{p}`' for p in args.paste_files)}), "
        f"gõ tiếp {len(TAIL)} ký tự.",
        "",
        "| Tình huống | Mamba | Transformer |",
        "|---|---|---|",
        f"| Gõ câu ngắn ({len(SHORT)} ký tự) | {vn(mean(rows['Mamba']['short']))} ms/phím | "
        f"{vn(mean(rows['Transformer']['short']))} ms/phím |",
        f"| Lần dán đoạn {vn(len(long_text))} ký tự (nạp lại 1 lần) | {vn(mean(rows['Mamba']['paste']))} ms | "
        f"{vn(mean(rows['Transformer']['paste']))} ms |",
        f"| Gõ tiếp sau khi dán | {vn(mean(rows['Mamba']['after']))} ms/phím, trạng thái {vn(rows['Mamba']['mb'], 2)} MB | "
        f"{vn(mean(rows['Transformer']['after']))} ms/phím, KV cache {vn(rows['Transformer']['mb'], 1)} MB |",
        "",
        f"Ngữ cảnh cuối: Mamba {vn(rows['Mamba']['n'])} ký tự (toàn bộ), Transformer 1.024 ký tự cuối.",
    ]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
