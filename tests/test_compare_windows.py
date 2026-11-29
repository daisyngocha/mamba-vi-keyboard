"""evaluate/compare_windows.py — so BPC từng cửa sổ, đặc trưng cửa sổ (issue #25)."""
import json
import sys

import numpy as np

from data.loader import CharVocab
from evaluate import compare_windows as cw


def test_copy_ratio():
    assert cw.copy_ratio(list(range(20))) == 0.0                      # không lặp
    rep = [1, 2, 3, 4, 5, 6, 7, 8] * 3                                 # lặp lại nguyên khối
    # 16 vị trí được chấm (t = 9…24); 8-gram chỉ bắt đầu trùng từ t = 16 (đủ 1 chu kỳ) -> 9 / 16
    assert cw.copy_ratio(rep) == 9 / 16
    half = list(range(8)) + list(range(100, 108))
    assert cw.copy_ratio(half, n=4) == 0.0
    assert cw.copy_ratio([1, 2], n=8) == 0.0


def test_window_features():
    itos = ["<unk>", "<doc>", " ", "a", "B", "1", "ă"]
    f = cw.window_features([3, 4, 2, 5, 6, 0], itos)
    assert f["digit"] == 1 / 6 and f["unk"] == 1 / 6
    assert abs(f["non_letter"] - 3 / 6) < 1e-9                         # " ", "1", <unk>
    assert f["ascii"] == 2 / 3 and f["upper"] == 1 / 3                  # a, B, ă


def test_clusters():
    delta = np.zeros(200)
    delta[[10, 11, 12]] = -2.0                     # cụm b thắng liền nhau
    delta[50] = -3.0                               # 1 cửa sổ b thắng
    delta[100] = 1.5                               # a thắng
    assert cw.clusters(delta, top=2, sign=-1) == [(10, 12), (50, 50)]   # xếp theo tổng |Δ|: 6 > 3
    assert cw.clusters(delta, top=2, sign=+1) == [(100, 100)]           # chỉ lấy đúng chiều


def test_cli_end_to_end(tmp_path, monkeypatch, capsys):
    itos = ["<unk>", "<doc>", " ", "a", "b", "c", "d"]
    data = tmp_path / "data"
    data.mkdir()
    CharVocab(itos).save(data / "vocab.json")
    L, n_win = 16, 6
    rng = np.random.default_rng(0)
    rng.integers(2, len(itos), n_win * L + 1).astype(np.uint16).tofile(data / "test.bin")
    logs = tmp_path / "logs"
    logs.mkdir()
    wa = rng.uniform(1, 2, n_win).round(5).tolist()
    wb = [x - 0.1 * (i % 2) for i, x in enumerate(wa)]
    for run, w in [("mamba_L16_s0", wa), ("transformer_L16_s0", wb)]:
        (logs / f"{run}_eval.json").write_text(json.dumps({"run_name": run, "bpc": {"seq_len": L, "per_window": w}}))
    monkeypatch.setattr(sys, "argv", ["x", "--a", "mamba_L16_s0", "--b", "transformer_L16_s0", "--log_dir", str(logs),
                                      "--data_dir", str(data), "--top", "2"])
    cw.main()
    out = capsys.readouterr().out
    assert "b thắng 50,0%" in out.replace(".", ",") or "b thắng 50.0%" in out
    rows = (logs / "analysis" / "mamba_L16_s0_vs_transformer_L16_s0_windows.csv").read_text().splitlines()
    assert len(rows) == n_win + 1 and rows[0].startswith("window,start,bpc_a,bpc_b,delta,copy8")
