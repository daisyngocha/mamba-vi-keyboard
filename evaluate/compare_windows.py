"""So BPC từng cửa sổ test giữa 2 lượt và xem nội dung các cửa sổ chênh lệch nhiều nhất. Owner: DL (Cao Thu Hằng),
issue #25 — phần "cửa sổ test Transformer thắng nhiều".

Đọc `bpc.per_window` trong logs/<run>_eval.json của 2 lượt cùng L (cùng cửa sổ, eval_spec mục 1), giải mã văn bản cửa
sổ từ test.bin và tính vài đặc trưng để kiểm tra giả thuyết vì sao một model thắng:
- copy8: tỷ lệ vị trí mà chuỗi 8 ký tự kết thúc tại đó ĐÃ xuất hiện trước đó trong cùng cửa sổ (chép lại được từ
  ngữ cảnh — attention làm việc này dễ, Mamba phải nén vào trạng thái cố định). BPC chỉ nhìn ngữ cảnh trong cửa sổ.
- digit / ascii / upper / non_letter: tỷ lệ chữ số, chữ Latin không dấu, chữ hoa, ký tự không phải chữ cái;
- unk: tỷ lệ <unk>.
In: (1) tương quan Δ với từng đặc trưng trên mọi cửa sổ và Δ trung bình theo nhóm copy8; (2) các CỤM cửa sổ liền
nhau mà b thắng / a thắng nhiều nhất, kèm trích văn bản. Ghi bảng đầy đủ ra logs/analysis/<a>_vs_<b>_windows.csv.

Chạy (thư mục gốc repo; chỉ cần Dataset mamba-btl-data, không cần GPU hay checkpoint):
    python -m evaluate.compare_windows --a mamba_L256_s0 --b transformer_L256_s0
    python -m evaluate.compare_windows --a mamba_L1024_s0 --b transformer_L1024_s0 --top 8 --show 300
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate.common import is_letter

FEATURES = ["copy8", "digit", "ascii", "upper", "non_letter", "unk"]


def copy_ratio(text_ids: list[int], n: int = 8) -> float:
    """Tỷ lệ vị trí t ≥ n mà n-gram kết thúc tại t đã xuất hiện ở vị trí nhỏ hơn trong cùng chuỗi."""
    seen, hit, total = set(), 0, 0
    for t in range(n, len(text_ids) + 1):
        g = tuple(text_ids[t - n:t])
        if t > n:
            total += 1
            hit += g in seen
        seen.add(g)
    return hit / total if total else 0.0


def window_features(ids: list[int], itos: list[str], unk_id: int = 0) -> dict:
    chars = [itos[i] for i in ids]
    n = len(chars)
    letters = [c for c in chars if is_letter(c)]
    return {"copy8": copy_ratio(ids),
            "digit": sum(c.isdigit() for c in chars) / n,
            "ascii": sum(c.isascii() for c in letters) / max(1, len(letters)),
            "upper": sum(c.isupper() for c in letters) / max(1, len(letters)),
            "non_letter": 1 - len(letters) / n,
            "unk": sum(i == unk_id for i in ids) / n}


def clusters(delta: np.ndarray, top: int, sign: int, frac: float = 0.02, gap: int = 1) -> list[tuple[int, int]]:
    """Lấy ≈ frac số cửa sổ chênh nhiều nhất theo chiều `sign` (−1: b thắng, Δ < 0; +1: a thắng, Δ > 0), gom các cửa
    sổ liền nhau (cách ≤ gap) thành cụm; trả `top` cụm có tổng |Δ| lớn nhất (cửa sổ đầu, cửa sổ cuối)."""
    k = max(top, int(frac * len(delta)))
    order = np.argsort(sign * -delta)                     # sign=-1: Δ tăng dần; sign=+1: Δ giảm dần
    picked = sorted(int(w) for w in order[:k] if sign * delta[w] > 0)
    groups, cur = [], [picked[0]] if picked else []
    for w in picked[1:]:
        if w - cur[-1] <= gap:
            cur.append(w)
        else:
            groups.append(cur)
            cur = [w]
    if cur:
        groups.append(cur)
    groups.sort(key=lambda g: abs(delta[g[0]:g[-1] + 1].sum()), reverse=True)
    return [(g[0], g[-1]) for g in groups[:top]]


def load_windows(run: str, log_dir: Path) -> tuple[np.ndarray, int]:
    e = json.loads((log_dir / f"{run}_eval.json").read_text(encoding="utf-8"))
    b = e.get("bpc")
    if not b or "per_window" not in b:
        raise SystemExit(f"{run}: _eval.json chưa có bpc.per_window — chạy eval_run (BPC test) trước")
    return np.asarray(b["per_window"]), int(b["seq_len"])


def main():
    from data.loader import CharVocab, resolve_data_dir
    ap = argparse.ArgumentParser(description="So BPC từng cửa sổ test giữa 2 lượt cùng L")
    ap.add_argument("--a", required=True, help="lượt gốc, vd mamba_L256_s0")
    ap.add_argument("--b", required=True, help="lượt so sánh, vd transformer_L256_s0 (Δ = b − a)")
    ap.add_argument("--log_dir", default="logs")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--top", type=int, default=6, help="số cụm in ra mỗi chiều")
    ap.add_argument("--show", type=int, default=240, help="số ký tự trích mỗi cụm")
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    wa, La = load_windows(args.a, log_dir)
    wb, Lb = load_windows(args.b, log_dir)
    assert La == Lb and len(wa) == len(wb), "hai lượt phải cùng L (cùng cửa sổ)"
    L = La
    data_dir = resolve_data_dir(args.data_dir)
    vocab = CharVocab.load(data_dir / "vocab.json")
    ids = np.memmap(data_dir / "test.bin", dtype=np.uint16, mode="r")
    delta = wb - wa

    rows = []
    for i in range(len(wa)):
        w = [int(x) for x in ids[i * L:(i + 1) * L]]
        rows.append({"window": i, "start": i * L, "bpc_a": wa[i], "bpc_b": wb[i], "delta": delta[i],
                     **window_features(w, vocab.itos)})
    feats = {f: np.array([r[f] for r in rows]) for f in FEATURES}

    print(f"Δ = {args.b} − {args.a} | {len(wa)} cửa sổ × {L} | Δ trung bình {delta.mean():+.4f}, trung vị "
          f"{np.median(delta):+.4f} | b thắng {np.mean(delta < 0):.1%} cửa sổ")
    print("\n(1) Tương quan Pearson của Δ với đặc trưng cửa sổ (âm = đặc trưng càng cao thì b càng thắng):")
    for f in FEATURES:
        r = np.corrcoef(feats[f], delta)[0, 1] if feats[f].std() > 0 else float("nan")
        print(f"    {f:10s} r = {r:+.3f}   (trung bình {feats[f].mean():.3f})")
    q = np.quantile(feats["copy8"], [0, 0.5, 0.9, 1])
    print("    Δ trung bình theo copy8: " + " | ".join(
        f"{name} {delta[m].mean():+.4f} (n={m.sum()})" for name, m in [
            ("thấp (< trung vị)", feats["copy8"] < q[1]), ("trung vị–p90", (feats["copy8"] >= q[1]) & (feats["copy8"] < q[2])),
            ("cao (≥ p90)", feats["copy8"] >= q[2])] if m.any()))

    def show(title, sign):
        print(f"\n{title}")
        for s, e in clusters(delta, args.top, sign):
            text = vocab.decode([int(x) for x in ids[s * L:min((e + 1) * L, s * L + args.show)]])
            seg = slice(s, e + 1)
            print(f"  cửa sổ {s}–{e} (ký tự {s * L:,}–{(e + 1) * L:,}): BPC a {wa[seg].mean():.2f} · b {wb[seg].mean():.2f}"
                  f" · Δ {delta[seg].mean():+.2f} · copy8 {feats['copy8'][seg].mean():.2f} · digit {feats['digit'][seg].mean():.2f}"
                  f" · ascii {feats['ascii'][seg].mean():.2f}")
            print("    " + repr(text)[1:-1][:args.show + 40])

    show(f"(2) Cụm cửa sổ {args.b} THẮNG nhiều nhất:", -1)
    show(f"(3) Cụm cửa sổ {args.a} THẮNG nhiều nhất:", +1)

    out = log_dir / "analysis" / f"{args.a}_vs_{args.b}_windows.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    print(f"\nBảng đầy đủ: {out}")


if __name__ == "__main__":
    main()
