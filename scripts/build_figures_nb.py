"""Sinh notebooks/figures.ipynb (TN, issue #26). Chạy lại script này khi muốn đổi cấu trúc notebook;
còn để cập nhật hình khi có log mới thì chỉ cần mở notebook và Run All."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# figures — bảng và biểu đồ từ log huấn luyện (TN, issue #26)

Đọc toàn bộ `logs/<model>_L<L>_s<seed>.csv`, `logs/*_summary.json` và `logs/bench/*.csv` rồi sinh:

| # | Nội dung | Phục vụ | File ra (`figures/`) |
|---|---|---|---|
| Bảng 1 | Kiểm tra sức khỏe từng lượt (mục D tài liệu hướng dẫn) + số liệu điền Sheet | TN review PR log | `runs_summary.csv`, `runs_summary.md` |
| Hình 1 | Đường val BPC theo bước, mỗi L một khung, Mamba vs Transformer (nhiều seed: trung bình + dải min–max) | Câu hỏi 1 sơ bộ, kiểm tra hội tụ (Q10) | `fig1_val_bpc_by_L.png` |
| Hình 2 | Val BPC tốt nhất theo L | Câu hỏi 1 sơ bộ | `fig2_best_val_bpc_vs_L.png` |
| Hình 3 | Tốc độ huấn luyện và bộ nhớ đỉnh theo L (bench.py, T4) | Câu hỏi 2 | `fig3_train_speed_mem_vs_L.png` |
| Bảng 2 | Tốc độ bench + thời gian huấn luyện thực tế theo L | Câu hỏi 2 | `rq2_table.md` |
| Bảng 4 | Phân loại lỗi Top-1 sai: dấu thanh, dấu chữ, viết hoa, chữ gốc (`evaluate/errors.py`, eval_spec mục 6) | Lỗi đặc thù tiếng Việt | `errors_table.md` |
| Hình 4, Bảng 5 | Độ trễ 1 phím gõ (step + gợi ý) và kích thước trạng thái theo độ dài văn bản đã gõ T (`evaluate/latency.py`) | Câu hỏi 3 | `fig4_latency_vs_T.png`, `rq3_table.md` |
| Bảng 5b | Tóm tắt Câu hỏi 3: ms/phím của 2 model trên T4 và CPU 1 luồng, tỉ lệ Transformer / Mamba | Câu hỏi 3 | `rq3_summary.md` |
| Hình 5, Bảng 6 | Ngoại suy độ dài: BPC test và Top-3 khi ngữ cảnh lúc gợi ý dài hơn L lúc huấn luyện (`evaluate.ksr --l_ctx`) | Khám phá (Mô tả bài toán 4.3) | `fig5_extrapolation.png`, `extrapolation_table.md` |
| Hình 6, Bảng 7 | Δ BPC từng cửa sổ test theo mức lặp copy8 (`evaluate/compare_windows.py`) | Khám phá: vì sao Transformer thắng | `fig6_delta_bpc_by_copy8.png`, `copy8_table.md` |
| Bảng 8 | Độ nhạy ngân sách huấn luyện: cặp L256 s0 ở 200M vs 400M ký tự, áp quy tắc kết luận Q16 | Khám phá, câu hỏi "Mamba chưa học đủ?" | `budget_table.md` |
| Hình 7 | Câu hỏi 1 trên tập kiểm tra: BPC test, Top-3, KSR theo L (cùng số Bảng 3) | Câu hỏi 1, dùng cho slide | `fig7_rq1_test_by_L.png` |
| Bảng 3 | BPC toàn bộ test, Top-1/Top-3 (mode a, b, gộp) và KSR từ `logs/<run>_eval.json`, so ghép cặp Mamba vs Transformer (t ghép cặp, McNemar) | Câu hỏi 1 | `rq1_suggest_table.md` |

**Cách chạy:** mở từ thư mục gốc repo (hoặc `notebooks/`), Run All. Trên Kaggle: clone repo như cell 2 của `train_run.ipynb` rồi chạy notebook này (không cần GPU). Có log mới merge vào `logs/` thì chạy lại là hình tự cập nhật.

Lưu ý khi đọc: `val_bpc` lúc huấn luyện chỉ đo trên 20 batch val cố định, để theo dõi. Con số so sánh cuối cùng trong báo cáo là BPC trên toàn bộ test (`docs/eval_spec.md` mục 1) ở Bảng 3."""))

cells.append(code("""import json, math, re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
from IPython.display import Markdown, display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "train.py").exists() and (p / "logs").is_dir())
LOGS, OUT = ROOT / "logs", ROOT / "figures"
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))      # để import evaluate.* khi mở notebook từ notebooks/
OUT.mkdir(exist_ok=True)

RUN_RE = re.compile(r"^(mamba|transformer)_L(\\d+)_s(\\d+)$")      # bỏ try_*, compare_*, _smoke
MODELS = ["mamba", "transformer"]
LABEL = {"mamba": "Mamba", "transformer": "Transformer"}
COLOR = {"mamba": "#257de0", "transformer": "#f47230"}             # cố định theo model ở mọi hình
LS = [256, 1024, 4096]
FULL_STEPS = 6103                                                  # 200M ký tự / 32.768 ký tự mỗi bước (Q6, Q10)

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2,
    "legend.frameon": False,
})

def vn(x, nd=0):
    \"\"\"Số kiểu Việt Nam: 67.918 · 1,7151\"\"\"
    s = f"{x:,.{nd}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))        # trục y kiểu 1,7 thay cho 1.7

def end_labels(ax, items, min_gap, log=False):
    # Ghi giá trị cuối đường, đẩy hai nhãn gần nhau ra xa để không chồng (log=True: min_gap là hệ số nhân)
    items = sorted(items, key=lambda t: t[1])
    ys = [y for _, y, _ in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] * min_gap if log else ys[i - 1] + min_gap)
    for (x, _, txt), y in zip(items, ys):
        ax.annotate(txt, (x, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color="#333333",
                    annotation_clip=False)

print("Repo:", ROOT)"""))

cells.append(md("## Bảng 1 — Các lượt đã có log và kiểm tra sức khỏe"))

cells.append(code("""# --- bench: trung vị theo (model, L) ở batch chuẩn 32.768 ký tự/bước; bỏ các file quét theo B ---
bench_frames = []
for f in sorted((LOGS / "bench").glob("bench_*.csv")):
    b = pd.read_csv(f)
    if b.groupby(["model", "seq_len"]).batch_size.nunique().max() > 1:   # file quét B ở cùng L
        continue
    bench_frames.append(b.assign(file=f.stem))
bench = pd.concat(bench_frames, ignore_index=True)
bench = bench[(bench.status == "ok") & (bench.chars_per_step == 32768)]
bench_med = (bench.groupby(["model", "seq_len"])
             .agg(chars_per_sec=("chars_per_sec", "median"), cps_min=("chars_per_sec", "min"),
                  cps_max=("chars_per_sec", "max"), peak_mem_mb=("peak_mem_mb", "median"), n=("file", "nunique"))
             .reset_index())

# --- lượt huấn luyện ---
rows, curves = [], {}
for csv in sorted(LOGS.glob("*.csv")):
    m = RUN_RE.match(csv.stem)
    if not m:
        continue
    model, L, seed = m.group(1), int(m.group(2)), int(m.group(3))
    log = pd.read_csv(csv)
    val = log.dropna(subset=["val_bpc"])
    curves[csv.stem] = val[["step", "val_bpc"]]
    summ_path = LOGS / f"{csv.stem}_summary.json"
    s = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
    tail = val[val.step >= val.step.max() - 1103]                    # ≈ 1.000 bước cuối: lượt đủ 6.103 bước -> từ bước 5000 (như Q10)
    end = log.step.max() - 203                                       # ≈ 200 bước cuối, như Q10
    train_bits = log[(log.step >= end)].train_loss.mean() / math.log(2)
    val_end = val[val.step >= end].val_bpc.mean()
    tps = s.get("mean_tokens_per_sec", log.tokens_per_sec.median())
    ref = bench_med.query("model == @model and seq_len == @L").chars_per_sec
    ref = float(ref.iloc[0]) if len(ref) else float("nan")
    steps = int(s.get("steps", log.step.max()))
    rows.append({
        "run": csv.stem, "model": model, "L": L, "seed": seed, "steps": steps,
        "best_val_bpc": s.get("best_val_bpc", val.val_bpc.min()), "last_val_bpc": val.val_bpc.iloc[-1],
        "drop_last_1k": tail.val_bpc.iloc[0] - tail.val_bpc.iloc[-1],
        "gap_val_train": val_end - train_bits,
        "chars_per_sec": tps, "bench_cps": ref, "vs_bench_pct": 100 * (tps / ref - 1),
        "peak_mem_mb": s.get("peak_mem_mb", log.peak_mem_mb.max()),
        "gpu_hours": s.get("train_time_s", float("nan")) / 3600,
        "gpu": s.get("gpu_name", log.gpu_name.iloc[-1]), "resumed_from": s.get("resumed_from_step"),
    })

runs = pd.DataFrame(rows).sort_values(["L", "model", "seed"]).reset_index(drop=True)
runs["ok_steps"] = runs.steps == FULL_STEPS
runs["ok_gpu"] = runs.gpu.eq("Tesla T4")
runs["ok_speed"] = runs.vs_bench_pct.abs() <= 20
runs["ok_nan"] = [curves[r].val_bpc.notna().all() for r in runs.run]
runs["OK"] = runs[["ok_steps", "ok_gpu", "ok_speed", "ok_nan"]].all(axis=1)

runs.to_csv(OUT / "runs_summary.csv", index=False)
show = runs.assign(
    best_val_bpc=runs.best_val_bpc.map(lambda x: vn(x, 4)), drop_last_1k=runs.drop_last_1k.map(lambda x: vn(x, 4)),
    gap_val_train=runs.gap_val_train.map(lambda x: vn(x, 2)), chars_per_sec=runs.chars_per_sec.map(vn),
    vs_bench_pct=runs.vs_bench_pct.map(lambda x: f"{x:+.1f}%".replace(".", ",")),
    peak_mem_mb=runs.peak_mem_mb.map(vn), gpu_hours=runs.gpu_hours.map(lambda x: vn(x, 2)),
    OK=runs.OK.map({True: "đạt", False: "XEM LẠI"}),
)[["run", "steps", "best_val_bpc", "drop_last_1k", "gap_val_train", "chars_per_sec", "vs_bench_pct",
   "peak_mem_mb", "gpu_hours", "gpu", "OK"]]
show.columns = ["Lượt", "Bước", "Val BPC tốt nhất", "Giảm 1.000 bước cuối", "Val − train (bit)",
                "Ký tự/s", "So với bench", "Bộ nhớ đỉnh (MB)", "Giờ GPU", "GPU", "Kiểm tra"]
(OUT / "runs_summary.md").write_text(show.to_markdown(index=False, disable_numparse=True), encoding="utf-8")
display(Markdown(show.to_markdown(index=False, disable_numparse=True)))

bad = runs[~runs.OK]
for _, r in bad.iterrows():
    why = [n for n, ok in [("steps ≠ 6103", r.ok_steps), ("không phải T4", r.ok_gpu),
                           ("tốc độ lệch bench > 20%", r.ok_speed), ("có NaN", r.ok_nan)] if not ok]
    print(f"XEM LẠI {r.run}: " + ", ".join(why))
missing = [f"{m}_L{L}_s{s}" for m in MODELS for L, seeds in [(256, [0]), (1024, [0, 1, 2]), (4096, [0])]
           for s in seeds if f"{m}_L{L}_s{s}" not in set(runs.run)]
print(f"Đã có {len(runs)}/10 lượt. Còn thiếu: {', '.join(missing) if missing else 'không'}")"""))

cells.append(md("""## Hình 1 — Val BPC theo bước, mỗi L một khung

Cùng trục y để so được giữa các L. L = 1.024 có 3 seed: đường là trung bình, dải mờ là min–max giữa các seed."""))

cells.append(code("""fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
for ax, L in zip(axes, LS):
    has, ends = False, []
    for model in MODELS:
        names = [r for r in curves if RUN_RE.match(r) and RUN_RE.match(r).group(1) == model and int(RUN_RE.match(r).group(2)) == L]
        if not names:
            continue
        has = True
        wide = pd.concat([curves[n].set_index("step").val_bpc.rename(n) for n in names], axis=1).sort_index()
        mean = wide.mean(axis=1)
        ax.plot(mean.index, mean.values, color=COLOR[model], label=f"{LABEL[model]} ({len(names)} seed)")
        if len(names) > 1:
            ax.fill_between(wide.index, wide.min(axis=1), wide.max(axis=1), color=COLOR[model], alpha=0.18, linewidth=0)
        ends.append((mean.index[-1], mean.iloc[-1], vn(mean.iloc[-1], 4)))
    ax.set_title(f"L = {vn(L)}")
    ax.set_xlabel("Bước")
    if not has:
        ax.text(0.5, 0.5, "chưa có log", transform=ax.transAxes, ha="center", va="center", color="#999999")
    else:
        ax.legend(loc="upper right")
        end_labels(ax, ends, min_gap=0.055)
    ax.set_xlim(0, FULL_STEPS * 1.15)
axes[0].set_ylabel("Val BPC (càng thấp càng tốt)")
axes[0].set_ylim(1.6, 2.6)
axes[0].yaxis.set_major_formatter(COMMA)
fig.suptitle("Val BPC trong lúc huấn luyện — 200M ký tự, Tesla T4", x=0.01, ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "fig1_val_bpc_by_L.png", bbox_inches="tight")
plt.show()"""))

cells.append(md("""## Hình 2 — Val BPC tốt nhất theo L

Điểm là trung bình các seed, vạch dọc là min–max (chỉ có ở L = 1.024). Mới là `val_bpc` trên 20 batch — sơ bộ cho Câu hỏi 1, chưa phải BPC test."""))

cells.append(code("""agg = (runs.groupby(["model", "L"]).best_val_bpc.agg(["mean", "min", "max", "count"]).reset_index())
fig, ax = plt.subplots(figsize=(6.5, 4))
xpos = {L: i for i, L in enumerate(LS)}
for k, model in enumerate(MODELS):
    d = agg[agg.model == model]
    if d.empty:
        continue
    x = [xpos[L] + (k - 0.5) * 0.12 for L in d.L]
    ax.errorbar(x, d["mean"], yerr=[d["mean"] - d["min"], d["max"] - d["mean"]], fmt="o-", color=COLOR[model],
                markersize=7, capsize=3, label=LABEL[model])
    for xi, (_, r) in zip(x, d.iterrows()):
        ax.annotate(vn(r["mean"], 4) + (f"  (n={int(r['count'])})" if r["count"] > 1 else ""), (xi, r["mean"]),
                    xytext=(0, 9 if model == "mamba" else -14), textcoords="offset points", ha="center",
                    fontsize=9, color="#333333")
ax.set_xticks(range(len(LS)), [vn(L) for L in LS])
ax.set_xlim(-0.5, len(LS) - 0.5)
ax.set_xlabel("Độ dài ngữ cảnh khi huấn luyện L")
ax.set_ylabel("Val BPC tốt nhất")
ax.set_title("Val BPC tốt nhất theo L", loc="left", pad=14)
ax.margins(y=0.25)
ax.yaxis.set_major_formatter(COMMA)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "fig2_best_val_bpc_vs_L.png", bbox_inches="tight")
plt.show()"""))

cells.append(md("""## Hình 3 — Câu hỏi 2: tốc độ huấn luyện và bộ nhớ đỉnh theo L

Từ `bench.py` (tuần 1, T4, fp16, 32.768 ký tự/bước, token ngẫu nhiên): điểm là trung vị các lần chạy, vạch dọc là min–max. L = 8.192 và 16.384 là phần khám phá vượt thiết kế. Hai đại lượng khác đơn vị nên vẽ hai khung riêng."""))

cells.append(code("""fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
for model in MODELS:
    d = bench_med[bench_med.model == model].sort_values("seq_len")
    a1.errorbar(d.seq_len, d.chars_per_sec / 1000, yerr=[(d.chars_per_sec - d.cps_min) / 1000, (d.cps_max - d.chars_per_sec) / 1000],
                fmt="o-", color=COLOR[model], markersize=6, capsize=3, label=LABEL[model])
    a2.plot(d.seq_len, d.peak_mem_mb / 1024, "o-", color=COLOR[model], markersize=6, label=LABEL[model])
    last = d.iloc[-1]
    a1.annotate(f"{vn(last.chars_per_sec / 1000)}k", (last.seq_len, last.chars_per_sec / 1000), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color="#333333")
for a in (a1, a2):
    a.set_xscale("log", base=2)
    ticks = sorted(bench_med.seq_len.unique())
    a.set_xticks(ticks, [vn(t) for t in ticks])
    a.minorticks_off()
    a.set_xlabel("Độ dài chuỗi L (thang log)")
    a.legend()
a1.axvspan(6000, 20000, color="#f2f2f2", zorder=0)
a1.text(11000, a1.get_ylim()[1] * 0.97, "khám phá", ha="center", va="top", fontsize=9, color="#888888")
a1.set_ylabel("Nghìn ký tự / giây")
a1.set_ylim(bottom=0)
a1.set_title("Tốc độ huấn luyện (cao hơn là tốt hơn)", loc="left")
a2.set_ylabel("Bộ nhớ GPU đỉnh (GB)")
a2.set_ylim(0, 4)
a2.yaxis.set_major_formatter(COMMA)
a2.set_title("Bộ nhớ đỉnh khi huấn luyện", loc="left")
fig.suptitle("Câu hỏi 2 — bench.py, Tesla T4, fp16, 32.768 ký tự/bước", x=0.01, ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "fig3_train_speed_mem_vs_L.png", bbox_inches="tight")
plt.show()"""))

cells.append(md("## Bảng 2 — Câu hỏi 2: tốc độ bench và thời gian huấn luyện thực tế theo L"))

cells.append(code("""wide = bench_med.pivot(index="seq_len", columns="model", values=["chars_per_sec", "peak_mem_mb"])
t = pd.DataFrame({
    "L": [vn(L) for L in wide.index],
    "Transformer ký tự/s": wide[("chars_per_sec", "transformer")].map(vn).values,
    "Mamba ký tự/s": wide[("chars_per_sec", "mamba")].map(vn).values,
    "Mamba / Transformer": (wide[("chars_per_sec", "mamba")] / wide[("chars_per_sec", "transformer")]).map(lambda x: vn(x, 2)).values,
    "Bộ nhớ T / M (MB)": [f"{vn(a)} / {vn(b)}" for a, b in zip(wide[("peak_mem_mb", "transformer")], wide[("peak_mem_mb", "mamba")])],
})
hours = runs.groupby(["L", "model"]).gpu_hours.mean().unstack()
t["Giờ GPU thực tế T / M"] = [
    " / ".join(vn(hours.loc[L, m], 2) if L in hours.index and m in hours.columns and pd.notna(hours.loc[L, m]) else "–"
               for m in ["transformer", "mamba"]) for L in wide.index]
(OUT / "rq2_table.md").write_text(t.to_markdown(index=False, disable_numparse=True), encoding="utf-8")
display(Markdown(t.to_markdown(index=False, disable_numparse=True)))
print("Giờ GPU thực tế = train_time_s trong *_summary.json (trung bình các seed); '–' = chưa có lượt.")"""))

cells.append(md("""## Bảng 3 — Câu hỏi 1: BPC test, độ chính xác gợi ý (Top-k) và KSR

Từ `logs/<run>_eval.json` (`evaluate/ksr.py`, fp16, T4). **BPC test**: toàn bộ `test.bin`, cửa sổ không chồng dài L (thấp hơn là tốt hơn). **Δ** = Transformer − Mamba cùng L, seed. **p BPC**: kiểm định t ghép cặp trên các khối ≈ 10k ký tự liền nhau của test (cùng khối cho 2 model; không dùng từng cửa sổ vì cửa sổ kề nhau cùng bài viết, không độc lập); **p Top-1 / p Top-3 (McNemar)**: kiểm định ghép cặp chính xác trên 2.000 vị trí của `typing_sim` (từ `logs/<run>_suggest.jsonl`); **p KSR**: t ghép cặp trên KSR của 50 đoạn mô phỏng gõ (`per_passage`, cùng đoạn cho 2 model). p lớn nghĩa là chênh lệch không có ý nghĩa thống kê."""))

cells.append(code("""from scipy.stats import binomtest, ttest_rel

def load_eval(run):
    p = LOGS / f"{run}_eval.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

def mcnemar(run_m, run_t, key):
    pm, pt = LOGS / f"{run_m}_suggest.jsonl", LOGS / f"{run_t}_suggest.jsonl"
    if not (pm.exists() and pt.exists()):
        return float("nan")
    M = [json.loads(l) for l in open(pm, encoding="utf-8")]
    T = [json.loads(l) for l in open(pt, encoding="utf-8")]
    b = sum(m[key] and not t[key] for m, t in zip(M, T))
    c = sum(t[key] and not m[key] for m, t in zip(M, T))
    return binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0

BLOCK_CHARS = 10_240   # khối ≈ 10k ký tự liền nhau: cửa sổ kề nhau cùng bài viết nên không độc lập

def p_bpc(em, et):
    # t ghép cặp trên trung bình BPC theo khối ≈ 10k ký tự (40 cửa sổ ở L256, 2 cửa sổ ở L4096)
    import numpy as np
    bm, bt = em.get("bpc", {}), et.get("bpc", {})
    wm, wt = bm.get("per_window"), bt.get("per_window")
    if not (wm and wt and len(wm) == len(wt)):
        return float("nan")
    k = max(1, BLOCK_CHARS // bm["seq_len"])
    n = len(wm) // k
    if n < 2:
        return float("nan")
    blk = lambda w: np.asarray(w[: n * k]).reshape(n, k).mean(1)
    return ttest_rel(blk(wt), blk(wm)).pvalue

def p_ksr(em, et):
    # t ghép cặp trên KSR của 50 đoạn (cùng đoạn cho 2 model, khớp theo vị trí bắt đầu)
    pm, pt = em.get("ksr", {}).get("per_passage"), et.get("ksr", {}).get("per_passage")
    if not (pm and pt) or [x["start"] for x in pm] != [x["start"] for x in pt]:
        return float("nan")
    return ttest_rel([x["ksr"] for x in pt], [x["ksr"] for x in pm]).pvalue

NAN = float("nan")

rows3 = []
for L in LS:
    for seed in (0, 1, 2):
        rm, rt = f"mamba_L{L}_s{seed}", f"transformer_L{L}_s{seed}"
        em, et = load_eval(rm), load_eval(rt)
        for run, e in [(rm, em), (rt, et)]:
            if e is None or not ({"topk", "bpc"} & e.keys()):
                continue
            t, k = e.get("topk"), e.get("ksr", {})
            rows3.append({"Lượt": run, "BPC test": e.get("bpc", {}).get("bpc", NAN),
                          "Top-1": t["all"]["top1"] if t else NAN, "Top-3": t["all"]["top3"] if t else NAN,
                          "Top-3 a": t["a"]["top3"] if t else NAN, "Top-3 b": t["b"]["top3"] if t else NAN,
                          "KSR": k.get("ksr", NAN), "ms/vị trí": t.get("ms_per_item") if t else NAN})
        if em and et:
            def d(f):
                try:
                    return f(et) - f(em)
                except (KeyError, TypeError):
                    return NAN
            rows3.append({"Lượt": f"Δ (T − M) L{L} s{seed}",
                          "BPC test": d(lambda e: e["bpc"]["bpc"]),
                          "Top-1": d(lambda e: e["topk"]["all"]["top1"]),
                          "Top-3": d(lambda e: e["topk"]["all"]["top3"]),
                          "Top-3 a": d(lambda e: e["topk"]["a"]["top3"]),
                          "Top-3 b": d(lambda e: e["topk"]["b"]["top3"]),
                          "KSR": d(lambda e: e["ksr"]["ksr"]), "ms/vị trí": NAN, "p BPC": p_bpc(em, et),
                          "p KSR": p_ksr(em, et),
                          "p Top-1": mcnemar(rm, rt, "hit1"), "p Top-3": mcnemar(rm, rt, "hit3")})
t3 = pd.DataFrame(rows3)
if t3.empty:
    print("Chưa có logs/*_eval.json")
else:
    fmt = t3.copy()
    for c, nd in [("BPC test", 4), ("Top-1", 3), ("Top-3", 3), ("Top-3 a", 3), ("Top-3 b", 3), ("KSR", 3)]:
        fmt[c] = [("" if pd.isna(v) else (f"{v:+.{nd}f}" if str(n).startswith("Δ") else f"{v:.{nd}f}").replace(".", ","))
                  for v, n in zip(t3[c], t3["Lượt"])]
    if "ms/vị trí" in fmt:
        fmt["ms/vị trí"] = ["" if pd.isna(v) else f"{v:.2f}".replace(".", ",") for v in t3["ms/vị trí"]]
    for c in ["p BPC", "p KSR", "p Top-1", "p Top-3"]:
        if c in fmt:
            fmt[c] = ["" if pd.isna(v) else ("<0,001" if v < 0.001 else f"{v:.3f}".replace(".", ",")) for v in t3[c]]
    (OUT / "rq1_suggest_table.md").write_text(fmt.fillna("").to_markdown(index=False, disable_numparse=True), encoding="utf-8")
    display(Markdown(fmt.fillna("").to_markdown(index=False, disable_numparse=True)))"""))

cells.append(md("""## Bảng 4 — Lỗi đặc thù tiếng Việt trên các ca Top-1 sai

Khóa `errors` trong `logs/<run>_eval.json` (`evaluate/errors.py`, eval_spec mục 6). Tỷ lệ tính trên số ca Top-1 sai (mode a + b). **Target viết hoa** = trong nhóm sai chữ gốc, tỷ lệ từ đúng là tên riêng / đầu câu."""))

cells.append(code("""from evaluate.errors import CATEGORIES, LABELS
rows4 = []
for L in LS:
    for seed in (0, 1, 2):
        for m in ("mamba", "transformer"):
            run = f"{m}_L{L}_s{seed}"
            e = load_eval(run)
            if e is None or "errors" not in e:
                continue
            a = e["errors"]["all"]
            row = {"Lượt": run, "Top-1 sai": f"{a['n_top1_wrong']}/{a['n_positions']}"}
            row.update({LABELS[c]: f"{a['rates'][c]:.1%}".replace(".", ",") for c in CATEGORIES})
            cg = a["counts"]["chu_goc"]
            row["Target viết hoa (trong chữ gốc)"] = f"{a['chu_goc_target_capitalized'] / cg:.0%}" if cg else ""
            rows4.append(row)
t4 = pd.DataFrame(rows4)
if t4.empty:
    print("Chưa có khóa errors — chạy python -m evaluate.errors --run <run> hoặc eval_run")
else:
    t4 = t4.loc[:, (t4 != "0,0%").any()]          # bỏ cột loại lỗi không xuất hiện ở lượt nào
    (OUT / "errors_table.md").write_text(t4.to_markdown(index=False, disable_numparse=True), encoding="utf-8")
    display(Markdown(t4.to_markdown(index=False, disable_numparse=True)))"""))

cells.append(md("""## Hình 4, Bảng 5 — Câu hỏi 3: độ trễ khi gõ và bộ nhớ theo độ dài văn bản đã gõ T

Từ `logs/latency/<run>_<thiết bị>[_run<k>].csv` (`evaluate/latency.py`, eval_spec mục 5): nạp trước T ký tự test, rồi đo 50 phím liên tiếp, mỗi phím = `step` + gợi ý (beam 5). Trung vị; batch 1. Một thiết bị đo nhiều lần (`_run1`, `_run2`) thì lấy trung bình các lần, cột **Lệch** = (lớn nhất − nhỏ nhất) / trung bình của ms/phím. **State** = trạng thái Mamba / KV cache Transformer của 1 chuỗi sau khi nạp T ký tự. **Model MB** tính theo độ chính xác lúc đo (fp16 trên T4, fp32 trên CPU). T > L lúc huấn luyện chỉ dùng để đo tốc độ, bộ nhớ; chất lượng gợi ý khi đó xem Hình 5."""))

cells.append(code("""frames = []
for f in sorted((LOGS / "latency").glob("*.csv")):
    d = pd.read_csv(f)
    m_ = re.search(r"_run(\\d+)$", f.stem)
    d["rep"] = int(m_.group(1)) if m_ else 1
    frames.append(d)
raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
CPU_NAME = ""
for lf in sorted((LOGS / "latency").glob("lscpu*.txt")):
    mm = re.search(r"Model name:\\s*(.+)", lf.read_text(encoding="utf-8"))
    CPU_NAME = mm.group(1).strip() if mm else CPU_NAME
if raw.empty:
    print("Chưa có logs/latency/*.csv — chạy python -m evaluate.latency --run <run> (eval_run: LATENCY = True)")
else:
    # latency.py ghi model_mb theo fp16; tính lại theo dtype lúc đo
    raw["model_mb"] = raw.params * raw["dtype"].map({"fp32": 4, "fp16": 2}).fillna(2) / 2**20
    keys = ["device", "dtype", "run", "model", "train_L", "T"]
    lat = raw.groupby(keys, as_index=False).agg(
        total_ms=("total_ms", "mean"), step_ms=("step_ms", "mean"), suggest_ms=("suggest_ms", "mean"),
        total_p90_ms=("total_p90_ms", "mean"), peak_mem_mb=("peak_mem_mb", "mean"), state_mb=("state_mb", "mean"),
        model_mb=("model_mb", "first"), n_rep=("rep", "nunique"),
        spread=("total_ms", lambda s: (s.max() - s.min()) / s.mean()))

    def dev_title(dev, g):
        n = int(g.n_rep.max())
        rep_txt = f", trung bình {n} lần đo" if n > 1 else ""
        if str(dev).lower().startswith("cpu"):
            th = re.sub(r"\\D", "", str(dev)) or "?"
            return f"CPU {th} luồng" + (f" ({CPU_NAME})" if CPU_NAME else "") + f", {g['dtype'].iloc[0]}, batch 1{rep_txt}"
        return f"{dev}, {g['dtype'].iloc[0]}, batch 1{rep_txt}"

    for dev, g in lat.groupby("device"):
        is_cpu = str(dev).lower().startswith("cpu")
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
        ends1, ends2 = [], []
        for run, d in g.groupby("run"):
            d = d.sort_values("T")
            m = d.model.iloc[0]
            lab = f"{LABEL[m]} (train L = {vn(d.train_L.iloc[0])})"
            a1.plot(d["T"], d.total_ms, "o-", color=COLOR[m], markersize=6, label=f"{lab}: tổng")
            a1.plot(d["T"], d.step_ms, "o--", color=COLOR[m], markersize=4, alpha=0.6, label=f"{lab}: chỉ step")
            a2.plot(d["T"], d.state_mb, "o-", color=COLOR[m], markersize=6, label=lab)
            last = d.iloc[-1]
            ends1.append((last["T"], last.total_ms, f"{vn(last.total_ms, 0 if last.total_ms >= 100 else 1)} ms"))
            ends2.append((last["T"], last.state_mb, f"{vn(last.state_mb, 2)} MB"))
        if is_cpu:          # Transformer trải từ vài chục tới vài nghìn ms -> thang log để thấy cả 2 đường
            a1.set_yscale("log")
            a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v)))
            ymax = g[["total_ms", "step_ms"]].max().max()
            a1.set_ylim(g.step_ms.min() * 0.6, ymax * 6)
            end_labels(a1, ends1, min_gap=1.5, log=True)
        else:
            a1.set_ylim(0, g[["total_ms", "step_ms"]].max().max() * 1.55)
            end_labels(a1, ends1, min_gap=a1.get_ylim()[1] * 0.06)
        a2.set_ylim(bottom=0)
        end_labels(a2, ends2, min_gap=a2.get_ylim()[1] * 0.06)
        for a in (a1, a2):
            a.set_xscale("log", base=2)
            ticks = sorted(g["T"].unique())
            a.set_xticks(ticks, [vn(t) for t in ticks])
            a.minorticks_off()
            a.set_xlabel("Độ dài văn bản đã gõ T (ký tự, thang log)")
        a1.set_ylabel("ms / phím gõ (trung vị 50 phím" + (", thang log)" if is_cpu else ")"))
        a1.set_title("Độ trễ 1 phím: step + 3 gợi ý (thấp hơn là tốt hơn)", loc="left")
        a1.legend(fontsize=8, loc="upper left", ncol=2)
        a2.set_ylabel("MB / chuỗi")
        a2.yaxis.set_major_formatter(COMMA)
        a2.set_title("Kích thước trạng thái (KV cache / SSM state)", loc="left")
        a2.legend()
        fig.suptitle("Câu hỏi 3 — " + dev_title(dev, g), x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        tag = "".join(c for c in str(dev).lower().replace("tesla ", "") if c.isalnum())
        fig.savefig(OUT / ("fig4_latency_vs_T.png" if str(dev).lower().startswith("tesla") else f"fig4_latency_vs_T_{tag}.png"),
                    bbox_inches="tight")
        plt.show()

    t5 = lat.sort_values(["device", "model", "train_L", "T"])[["device", "run", "T", "total_ms", "step_ms", "suggest_ms",
                                                                "total_p90_ms", "peak_mem_mb", "state_mb", "model_mb",
                                                                "n_rep", "spread"]]
    t5 = t5.rename(columns={"device": "Thiết bị", "run": "Lượt", "total_ms": "ms/phím", "step_ms": "step ms",
                            "suggest_ms": "gợi ý ms", "total_p90_ms": "p90 ms", "peak_mem_mb": "Bộ nhớ đỉnh MB",
                            "state_mb": "State MB", "model_mb": "Model MB", "n_rep": "Số lần đo", "spread": "Lệch"})
    fmt = t5.copy()
    for c, nd in [("ms/phím", 1), ("step ms", 2), ("gợi ý ms", 1), ("p90 ms", 1), ("Bộ nhớ đỉnh MB", 0), ("State MB", 2), ("Model MB", 1)]:
        fmt[c] = [("" if pd.isna(v) else vn(v, nd)) for v in t5[c]]
    fmt["T"] = [vn(v) for v in t5["T"]]
    fmt["Lệch"] = [("" if n < 2 else f"{vn(100 * v, 1)}%") for n, v in zip(t5["Số lần đo"], t5["Lệch"])]
    (OUT / "rq3_table.md").write_text(fmt.to_markdown(index=False, disable_numparse=True), encoding="utf-8")
    display(Markdown(fmt.to_markdown(index=False, disable_numparse=True)))"""))

cells.append(md("""## Bảng 5b — Tóm tắt Câu hỏi 3: ms/phím theo thiết bị, tỉ lệ Transformer / Mamba

Cặp lượt cùng L lúc huấn luyện, mỗi thiết bị một cặp cột. Tỉ lệ > 1: Mamba nhanh hơn."""))

cells.append(code("""if raw.empty:
    print("Chưa có số đo cho Câu hỏi 3")
else:
    parts = []
    for (dev, L), g in lat.groupby(["device", "train_L"]):
        if set(g.model) != set(MODELS):
            continue
        pv = g.pivot_table(index="T", columns="model", values="total_ms")
        short = "CPU" if str(dev).lower().startswith("cpu") else str(dev).replace("Tesla ", "")
        pv.columns = [f"{short} {LABEL[c]}" for c in pv.columns]
        pv[f"{short} T/M"] = pv[f"{short} Transformer"] / pv[f"{short} Mamba"]
        parts.append(pv)
    s5 = pd.concat(parts, axis=1).reset_index()
    fmt = s5.copy()
    for c in s5.columns:
        if c == "T":
            fmt[c] = [vn(v) for v in s5[c]]
        elif c.endswith("T/M"):
            fmt[c] = [("" if pd.isna(v) else vn(v, 1) + "×") for v in s5[c]]
        else:
            fmt[c] = [("" if pd.isna(v) else vn(v, 0 if v >= 100 else 1)) for v in s5[c]]
    (OUT / "rq3_summary.md").write_text(fmt.to_markdown(index=False, disable_numparse=True), encoding="utf-8")
    display(Markdown(fmt.to_markdown(index=False, disable_numparse=True)))"""))

cells.append(md("""## Hình 5, Bảng 6 — Ngoại suy độ dài: ngữ cảnh lúc gợi ý dài hơn L lúc huấn luyện

Từ các khóa `bpc_ctx<N>`, `topk_ctx<N>` trong `logs/<run>_eval.json` (`python -m evaluate.ksr --run <run> --l_ctx N --skip_ksr`). Dòng `l_ctx = L` là kết quả chính của lượt đó (Bảng 3). BPC ở mỗi `l_ctx` tính trên cửa sổ không chồng dài `l_ctx` nên số cửa sổ khác nhau; Top-k dùng cùng 2.000 vị trí, chỉ khác số ký tự model được nhìn."""))

cells.append(code("""rows = []
EXT_RE = re.compile(r"^(mamba|transformer)_L(\\d+)_s(\\d+)(?:_c(\\d+))?$")   # gồm cả lượt ngân sách khác (Q16)
for f in sorted(LOGS.glob("*_eval.json")):
    run = f.name[: -len("_eval.json")]
    mt = EXT_RE.match(run)
    if not mt:
        continue
    e = json.loads(f.read_text(encoding="utf-8"))
    ctxs = sorted(int(k[len("topk_ctx"):]) for k in e if k.startswith("topk_ctx"))
    if not ctxs:
        continue
    L = int(mt.group(2))
    for c, sfx in [(L, "")] + [(c, f"_ctx{c}") for c in ctxs]:
        t, b = e.get("topk" + sfx, {}), e.get("bpc" + sfx, {})
        rows.append({"run": run, "model": mt.group(1), "L": L, "budget": f"{mt.group(4) or 200}M", "l_ctx": c, "bpc": b.get("bpc"),
                     "top1": t.get("all", {}).get("top1"), "top3": t.get("all", {}).get("top3"),
                     "top3_a": t.get("a", {}).get("top3"), "top3_b": t.get("b", {}).get("top3")})
ext = pd.DataFrame(rows)
if ext.empty:
    print("Chưa có kết quả ngoại suy (khóa topk_ctx* trong _eval.json)")
else:
    ext = ext.sort_values(["L", "model", "l_ctx"])
    ext["ratio"] = ext.l_ctx / ext.L
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    ends1, ends2 = [], []
    for run, d in ext.groupby("run"):
        d = d.sort_values("ratio")
        m, L = d.model.iloc[0], d.L.iloc[0]
        lab = f"{LABEL[m]}: train L = {vn(L)}, {d.budget.iloc[0]} ký tự"
        # chỉ nối các điểm đo liền kề (1×, 2×, 4×); điểm xa (16×) nối bằng nét chấm mảnh để không gợi ý có điểm đo ở giữa
        style = dict(color=COLOR[m], markersize=7, marker="o" if L == 1024 else "s")
        dense = d.ratio.diff().dropna().max() <= 2 if len(d) > 1 else True
        for a, y in [(a1, d.bpc), (a2, 100 * d.top3)]:
            a.plot(d.ratio, y, ls="-" if dense else ":", lw=2 if dense else 1.2, label=lab, **style)
        last = d.iloc[-1]
        ends1.append((last.ratio, last.bpc, vn(last.bpc, 2)))
        ends2.append((last.ratio, 100 * last.top3, f"{vn(100 * last.top3, 0)}%"))
    a1.set_ylim(1, ext.bpc.max() * 1.12)
    a2.set_ylim(0, 105)
    end_labels(a1, ends1, min_gap=a1.get_ylim()[1] * 0.05)
    end_labels(a2, ends2, min_gap=5)
    ticks = sorted(ext.ratio.unique())
    for a in (a1, a2):
        a.axvline(1, color="#999999", ls=":", lw=1)
        a.set_xscale("log", base=2)
        a.set_xticks(ticks, [f"{vn(t)}×" for t in ticks])
        a.minorticks_off()
        a.set_xlim(0.85, max(ticks) * 1.6)
        a.set_xlabel("Ngữ cảnh khi gợi ý / L lúc huấn luyện (thang log; vạch chấm = 1×)")
    a1.set_ylabel("BPC test (bit / ký tự)")
    a1.yaxis.set_major_formatter(COMMA)
    a1.set_title("BPC test (thấp hơn là tốt hơn)", loc="left")
    a1.legend(loc="upper left", fontsize=8.5)
    a2.set_ylabel("Top-3 (%), gộp chức năng a + b")
    a2.set_title("Độ chính xác gợi ý Top-3", loc="left")
    a2.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("Ngoại suy độ dài — Transformer (RoPE) hỏng ngay khi ngữ cảnh vượt L; Mamba giữ nguyên tới 16×",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_extrapolation.png", bbox_inches="tight")
    plt.show()

    t6 = ext[["run", "l_ctx", "bpc", "top1", "top3", "top3_a", "top3_b"]].copy()
    fmt = t6.rename(columns={"run": "Lượt", "l_ctx": "l_ctx", "bpc": "BPC test", "top1": "Top-1", "top3": "Top-3",
                             "top3_a": "Top-3 (a)", "top3_b": "Top-3 (b)"})
    fmt["l_ctx"] = [vn(v) + (" (= L)" if v == L else "") for v, L in zip(ext.l_ctx, ext.L)]
    fmt["BPC test"] = [vn(v, 4) for v in t6.bpc]
    for c in ["Top-1", "Top-3", "Top-3 (a)", "Top-3 (b)"]:
        fmt[c] = [vn(v, 3) for v in fmt[c]]
    (OUT / "extrapolation_table.md").write_text(fmt.to_markdown(index=False, disable_numparse=True), encoding="utf-8")
    display(Markdown(fmt.to_markdown(index=False, disable_numparse=True)))"""))

cells.append(md("""## Hình 6, Bảng 7 — Δ BPC từng cửa sổ test theo mức lặp copy8

Từ `logs/analysis/<a>_vs_<b>_windows.csv` (`evaluate/compare_windows.py`). Δ = BPC Transformer − BPC Mamba trên cùng cửa sổ test dài L (âm: Transformer tốt hơn). **copy8** = tỉ lệ vị trí mà chuỗi 8 ký tự kết thúc tại đó đã xuất hiện trước đó trong cùng cửa sổ, tức phần văn bản chép lại được từ ngữ cảnh. Nhóm theo phân vị copy8 của từng L, giống output của `compare_windows`: thấp (< trung vị), trung vị – p90, cao (≥ p90)."""))

cells.append(code("""wrows, groups = [], []
GROUPS = ["thấp\\n(< trung vị)", "trung bình\\n(trung vị – p90)", "cao\\n(≥ p90)"]
for f in sorted((LOGS / "analysis").glob("*_windows.csv")):
    mt = re.match(r"^(mamba_L(\\d+)_s\\d+)_vs_(transformer_L\\d+_s\\d+)_windows$", f.stem)
    if not mt:
        continue
    d = pd.read_csv(f)
    L = int(mt.group(2))
    med, p90 = d.copy8.median(), d.copy8.quantile(0.9)
    d["grp"] = pd.cut(d.copy8, [-1, med, p90, 2], right=False, labels=GROUPS)
    g = d.groupby("grp", observed=False).delta.agg(["mean", "count"]).reset_index()
    g["L"] = L
    groups.append(g)
    wrows.append({"Cặp": f"{mt.group(1)} vs {mt.group(3)}", "L": L, "Số cửa sổ": len(d),
                  "Transformer thắng": (d.delta < 0).mean(), "Δ trung bình": d.delta.mean(),
                  "r(Δ, copy8)": d.delta.corr(d.copy8),
                  **{f"Δ copy8 {k.split(chr(10))[0]}": v for k, v in zip(GROUPS, g["mean"])}})
if not wrows:
    print("Chưa có logs/analysis/*_windows.csv — chạy python -m evaluate.compare_windows")
else:
    gg = pd.concat(groups, ignore_index=True)
    Ls = sorted(gg.L.unique())
    shades = ["#9aa5b1", "#3e4c59", "#616e7c", "#cbd2d9"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    w = 0.8 / len(Ls)
    for i, L in enumerate(Ls):
        d = gg[gg.L == L]
        r = next(x["r(Δ, copy8)"] for x in wrows if x["L"] == L)
        xs = [j + (i - (len(Ls) - 1) / 2) * w for j in range(len(GROUPS))]
        bars = ax.bar(xs, d["mean"], width=w * 0.92, color=shades[i % len(shades)],
                      label=f"L = {vn(L)}: {vn(d['count'].sum())} cửa sổ, r(Δ, copy8) = {vn(r, 2)}")
        for x, v, n in zip(xs, d["mean"], d["count"]):
            ax.annotate(vn(v, 3), (x, v), xytext=(0, 4 if v >= 0 else -4), textcoords="offset points",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=9, color="#333333")
    ax.axhline(0, color="#555555", lw=1)
    ax.set_xticks(range(len(GROUPS)), GROUPS)
    ax.set_xlabel("Mức lặp trong cửa sổ (copy8)")
    ax.set_ylabel("Δ BPC = Transformer − Mamba (bit)")
    ax.yaxis.set_major_formatter(COMMA)
    lo = gg["mean"].min()
    ax.set_ylim(lo * 1.35, max(0.05, gg["mean"].max() * 1.6))
    ax.text(0.99, 0.02, "dưới 0: Transformer tốt hơn", transform=ax.transAxes, ha="right", fontsize=9, color="#555555")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title("Đoạn văn càng lặp lại, Transformer càng thắng Mamba", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_delta_bpc_by_copy8.png", bbox_inches="tight")
    plt.show()

    t7 = pd.DataFrame(wrows).sort_values("L")
    fmt = t7.copy()
    fmt["L"] = [vn(v) for v in t7.L]
    fmt["Số cửa sổ"] = [vn(v) for v in t7["Số cửa sổ"]]
    fmt["Transformer thắng"] = [f"{vn(100 * v, 1)}%" for v in t7["Transformer thắng"]]
    for c in [c for c in t7.columns if c.startswith("Δ") or c.startswith("r(")]:
        fmt[c] = [vn(v, 3) for v in t7[c]]
    (OUT / "copy8_table.md").write_text(fmt.to_markdown(index=False, disable_numparse=True), encoding="utf-8")
    display(Markdown(fmt.to_markdown(index=False, disable_numparse=True)))"""))

cells.append(md("""## Bảng 8 — Độ nhạy theo ngân sách huấn luyện: L = 256, seed 0, 200 triệu vs 400 triệu ký tự (Q16)

Cặp lượt `<model>_L256_s0` (200M) và `<model>_L256_s0_c400` (400M, cùng cấu hình, lịch lr kéo theo số bước). Chỉ số như Bảng 3. **Giảm BPC** = BPC test 200M − 400M của từng model. **Quy tắc kết luận đặt trước khi có số** (`docs/decisions.md` Q16): Mamba giảm nhiều hơn Transformer từ 0,02 bit trở lên → Mamba hưởng lợi từ ngân sách nhiều hơn (khoảng cách ở L ≥ 1.024 có thể thu hẹp khi huấn luyện lâu hơn); dưới mức đó → Câu hỏi 1 không nhạy ngân sách. Dòng Δ: so ghép cặp Transformer − Mamba ở cùng ngân sách, kiểm định như Bảng 3. Lượt 400M chưa có log thì bỏ qua."""))

cells.append(code("""BUDGETS = [("200M", ""), ("400M", "_c400")]
Q16_THRESHOLD = 0.02

def load_summary(run):
    p = LOGS / f"{run}_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

def train_health(run):
    # như Bảng 1: val − train ≈ 200 bước cuối; mức giảm val BPC ≈ 1.000 bước cuối (âm = val đang tăng lại)
    p = LOGS / f"{run}.csv"
    if not p.exists():
        return NAN, NAN
    log = pd.read_csv(p)
    val = log.dropna(subset=["val_bpc"])
    end = log.step.max() - 203
    gap = val[val.step >= end].val_bpc.mean() - log[log.step >= end].train_loss.mean() / math.log(2)
    tail = val[val.step >= val.step.max() - 1103]
    return gap, tail.val_bpc.iloc[0] - tail.val_bpc.iloc[-1]

rows8, bpc = [], {}
for budget, sfx in BUDGETS:
    for m in MODELS:
        run = f"{m}_L256_s0{sfx}"
        e, s = load_eval(run), load_summary(run)
        if e is None and s is None:
            continue
        bpc[(m, budget)] = (e or {}).get("bpc", {}).get("bpc", NAN)
        t, k = (e or {}).get("topk"), (e or {}).get("ksr", {})
        gap, drop = train_health(run)
        rows8.append({"Lượt": run, "Ngân sách": budget, "Bước": (s or {}).get("steps", NAN),
                      "Val BPC tốt nhất": (s or {}).get("best_val_bpc", NAN),
                      "Giảm val 1.000 bước cuối": drop, "Val − train": gap,
                      "Giờ GPU": (s or {}).get("train_time_s", NAN) / 3600 if s else NAN,
                      "BPC test": bpc[(m, budget)], "Top-1": t["all"]["top1"] if t else NAN,
                      "Top-3": t["all"]["top3"] if t else NAN, "KSR": k.get("ksr", NAN)})
    rm, rt = f"mamba_L256_s0{sfx}", f"transformer_L256_s0{sfx}"
    em, et = load_eval(rm), load_eval(rt)
    if em and et and sfx:                       # Δ ở 200M đã có trong Bảng 3
        rows8.append({"Lượt": f"Δ (T − M) {budget}", "Ngân sách": budget,
                      "BPC test": et["bpc"]["bpc"] - em["bpc"]["bpc"],
                      "Top-1": et["topk"]["all"]["top1"] - em["topk"]["all"]["top1"],
                      "Top-3": et["topk"]["all"]["top3"] - em["topk"]["all"]["top3"],
                      "KSR": et["ksr"]["ksr"] - em["ksr"]["ksr"], "p BPC": p_bpc(em, et), "p KSR": p_ksr(em, et),
                      "p Top-3": mcnemar(rm, rt, "hit3")})

if not any(r["Ngân sách"] == "400M" for r in rows8):
    print("Chưa có log lượt _c400 (logs/<model>_L256_s0_c400_summary.json / _eval.json) — chạy train_run + eval_run theo Q16")
else:
    t8 = pd.DataFrame(rows8)
    fmt = t8.copy()
    for c, nd in [("Val BPC tốt nhất", 4), ("Giờ GPU", 2), ("BPC test", 4), ("Top-1", 3), ("Top-3", 3), ("KSR", 3)]:
        fmt[c] = [("" if pd.isna(v) else (f"{v:+.{nd}f}" if str(n).startswith("Δ") else f"{v:.{nd}f}").replace(".", ","))
                  for v, n in zip(t8[c], t8["Lượt"])]
    fmt["Giảm val 1.000 bước cuối"] = ["" if pd.isna(v) else f"{v:+.4f}".replace(".", ",") for v in t8["Giảm val 1.000 bước cuối"]]
    fmt["Val − train"] = ["" if pd.isna(v) else f"{v:.2f}".replace(".", ",") for v in t8["Val − train"]]
    fmt["Bước"] = ["" if pd.isna(v) else vn(v) for v in t8["Bước"]]
    for c in ["p BPC", "p KSR", "p Top-3"]:
        if c in fmt:
            fmt[c] = ["" if pd.isna(v) else ("<0,001" if v < 0.001 else f"{v:.3f}".replace(".", ",")) for v in t8[c]]
    md8 = fmt.fillna("").to_markdown(index=False, disable_numparse=True)

    gain = {m: bpc.get((m, "200M"), NAN) - bpc.get((m, "400M"), NAN) for m in MODELS}
    lines = [f"- Giảm BPC test khi tăng 200M → 400M: Mamba {vn(gain['mamba'], 4)} bit, Transformer {vn(gain['transformer'], 4)} bit"]
    if any(math.isnan(v) for v in gain.values()):
        lines.append("- Chưa đủ BPC test của cả 4 lượt để áp quy tắc Q16 (chạy eval_run cho lượt _c400)")
    else:
        diff = gain["mamba"] - gain["transformer"]
        if diff >= Q16_THRESHOLD:
            verdict = "**Mamba hưởng lợi từ ngân sách nhiều hơn** — ghi là hạn chế, sửa thông điệp Q18"
        elif diff <= -Q16_THRESHOLD:
            verdict = ("**Transformer hưởng lợi nhiều hơn** — khoảng cách nới rộng về phía Transformer; Transformer thắng "
                       "không phải vì Mamba chưa học đủ → giữ thông điệp Q18")
        else:
            verdict = "**Không nhạy ngân sách** (hai model giảm như nhau) — giữ thông điệp Q18"
        lines.append(f"- Chênh mức giảm (Mamba − Transformer) = {vn(diff, 4)} bit, ngưỡng Q16 = {vn(Q16_THRESHOLD, 2)} → {verdict}")
    md8 += "\\n\\n" + "\\n".join(lines)
    (OUT / "budget_table.md").write_text(md8, encoding="utf-8")
    display(Markdown(md8))"""))

cells.append(md("""## Hình 7 — Câu hỏi 1 trên tập kiểm tra: BPC test, Top-3 và KSR theo L

Cùng số với Bảng 3 (chỉ 10 lượt chính, 200M ký tự). Điểm = trung bình các seed, vạch dọc = min–max (chỉ có ở L = 1.024, 3 seed). BPC ở các L khác nhau không cùng điều kiện ngữ cảnh (eval_spec mục 1) — chỉ so 2 model cùng L."""))

cells.append(code("""recs = []
for f in sorted(LOGS.glob("*_eval.json")):
    run = f.name[: -len("_eval.json")]
    mt = RUN_RE.match(run)
    if not mt:
        continue
    e = json.loads(f.read_text(encoding="utf-8"))
    if "bpc" not in e or "topk" not in e:
        continue
    recs.append({"model": mt.group(1), "L": int(mt.group(2)), "bpc": e["bpc"]["bpc"],
                 "top3": 100 * e["topk"]["all"]["top3"], "ksr": 100 * e.get("ksr", {}).get("ksr", NAN)})
r7 = pd.DataFrame(recs)
if r7.empty:
    print("Chưa có _eval.json")
else:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [("bpc", "BPC test (bit / ký tự) — thấp hơn là tốt hơn", 3), ("top3", "Top-3 (%), gộp a + b", 1),
              ("ksr", "KSR — tỷ lệ phím tiết kiệm (%)", 1)]
    xpos = {L: i for i, L in enumerate(LS)}
    for ax, (col, title, nd) in zip(axes, panels):
        agg = r7.groupby(["model", "L"])[col].agg(["mean", "min", "max", "count"]).reset_index()
        for k, model in enumerate(MODELS):
            d = agg[agg.model == model]
            x = [xpos[L] + (k - 0.5) * 0.12 for L in d.L]
            ax.errorbar(x, d["mean"], yerr=[d["mean"] - d["min"], d["max"] - d["mean"]], fmt="o-",
                        color=COLOR[model], markersize=7, capsize=3, label=LABEL[model])
            for xi, (_, rr) in zip(x, d.iterrows()):
                up = (model == "mamba") == (col == "bpc")      # nhãn đặt phía ngoài cặp đường
                ax.annotate(vn(rr["mean"], nd), (xi, rr["mean"]), xytext=(7, 7 if up else -9),
                            textcoords="offset points", ha="left", va="center", fontsize=8.5, color="#333333")
        ax.set_xticks(range(len(LS)), [vn(L) for L in LS])
        ax.set_xlim(-0.5, len(LS) - 0.5)
        ax.set_xlabel("L lúc huấn luyện")
        ax.set_title(title, loc="left", fontsize=10)
        ax.margins(y=0.3)
        ax.yaxis.set_major_formatter(COMMA)
    axes[0].legend(loc="lower left")
    axes[1].text(0.99, 0.02, "trục y không bắt đầu từ 0", transform=axes[1].transAxes, ha="right", fontsize=8, color="#777777")
    fig.suptitle("Câu hỏi 1 — L = 256: ngang nhau; L ≥ 1.024: Transformer chính xác hơn (tập kiểm tra)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_rq1_test_by_L.png", bbox_inches="tight")
    plt.show()"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})
nbf.write(nb, "notebooks/figures.ipynb")
print("Đã ghi notebooks/figures.ipynb")
