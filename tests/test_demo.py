"""demo/live.py (issue #63) — CPU, không cần dữ liệu thật, không cần Gradio.

LiveContext phải cho đúng gợi ý như suggest(model, vocab, text, l_ctx) tính lại từ đầu, dù người dùng gõ thêm, xóa,
sửa ký tự cuối kiểu Telex, dán đoạn dài hay sửa giữa văn bản.
"""
import pytest
import torch

from data.loader import CharVocab
from demo.live import LiveContext, insert_word, state_mb, word_prefix
from evaluate.common import TypingContext
from evaluate.suggest import suggest
from tests.test_models import _cfg

ITOS = ["<unk>", "<doc>", " ", ".", ",", "a", "b", "c", "đ", "d", "á", "H", "ô"]
VOCAB = CharVocab(ITOS)
NAMES = ["mamba", "transformer"]


def _tiny(name):
    torch.manual_seed(3)
    from models import build_model
    over = {"d_model": 32, "n_layer": 2}
    if name == "transformer":
        over["n_head"] = 2
    return build_model(_cfg(name, **over), len(ITOS)).eval()      # CPU -> Mamba backend torch


# ---------- chèn từ ----------
@pytest.mark.parametrize("text, word, out", [
    ("Hôm nay trời đ", "đẹp", "Hôm nay trời đẹp "),          # (a) thay phần từ đang gõ dở
    ("Hôm nay trời ", "mưa", "Hôm nay trời mưa "),           # (b) nối sau dấu cách
    ("Xin chào, b", "bạn", "Xin chào, bạn "),                 # dấu phẩy là ký tự kết thúc từ
    ("", "Hôm", "Hôm "),
    ("abc", "", "abc"),                                       # nút rỗng: không đổi
])
def test_insert_word(text, word, out):
    assert insert_word(text, word) == out


def test_word_prefix():
    assert word_prefix("Hôm nay trời đ") == "đ"
    assert word_prefix("Hôm nay trời ") == ""
    assert word_prefix("a.b") == "b"


# ---------- LiveContext khớp tính lại từ đầu ----------
SEQUENCE = [
    "a", "ab", "ab ", "ab c", "ab cd",
    "ab cđ",                                  # Telex: d -> đ (sửa ký tự cuối)
    "ab cđa", "ab cđá",                       # dấu thanh
    "ab cđ",                                  # Backspace 1 ký tự
    "ab",                                     # xóa nhiều
    "ab, Hôm ba",                              # gõ tiếp
    "ab, Hôm ba " + "abc ab. " * 12,          # dán đoạn dài (> max_steps, > l_ctx nhỏ)
    "ab, Hôm ba " + "abc ab. " * 12 + "c",
    "ab, Hôm ba " + "abc ab. " * 12 + "cá",
    "ab, Hôm XY",                              # sửa giữa văn bản (ký tự lạ -> <unk>)
    "",                                       # xóa hết
    "H",
]


def _ref_logits(model, text, l_ctx):
    return TypingContext(model, VOCAB, l_ctx or max(1, len(text)), text).current()[0]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("l_ctx", [None, 16])
def test_live_matches_recompute(name, l_ctx):
    model = _tiny(name)
    live = LiveContext(model, VOCAB, l_ctx=l_ctx, keep=4, max_steps=20)
    for text in SEQUENCE:
        r = live.type_and_suggest(text)
        assert live.text == text
        if not text:
            assert r["words"] == []
            continue
        got = live.hist[-1][1]
        want = _ref_logits(model, text, l_ctx)
        torch.testing.assert_close(got.float(), want.float(), atol=2e-4, rtol=1e-4), (name, l_ctx, text)
        assert r["words"] == suggest(model, VOCAB, text, l_ctx=l_ctx), (name, l_ctx, text)


@pytest.mark.parametrize("name", NAMES)
def test_live_is_incremental(name):
    """Gõ thêm 1 ký tự / sửa ký tự cuối chỉ chạy step(), không nạp lại cả chuỗi (khi còn trong cửa sổ)."""
    model = _tiny(name)
    live = LiveContext(model, VOCAB, l_ctx=None, keep=4)
    for i in range(1, 6):                     # gõ từng ký tự như người dùng thật
        live.update("ab cd"[:i])
    live.update("ab cd ")
    assert live.last_op == "1 step"
    live.update("ab cđ")                      # quay lui 2 ký tự (bỏ " ", d -> đ)
    assert live.last_op == "1 step"
    assert len(live.hist) <= live.keep + 1


def test_sliding_window_reprefills():
    model = _tiny("transformer")
    live = LiveContext(model, VOCAB, l_ctx=16)
    live.update("abc ab. " * 3)               # 24 ký tự > 16
    live.update("abc ab. " * 3 + "a")
    assert live.last_op == "nạp lại 16 ký tự"


def test_state_mb_constant_for_mamba():
    m = LiveContext(_tiny("mamba"), VOCAB)
    t = LiveContext(_tiny("transformer"), VOCAB)
    s_m, s_t = [], []
    for text in ["ab", "ab " * 20]:
        s_m.append(m.type_and_suggest(text)["state_mb"])
        s_t.append(t.type_and_suggest(text)["state_mb"])
    assert s_m[0] == s_m[1] > 0                # trạng thái Mamba cố định
    assert s_t[1] > s_t[0] > 0                 # KV cache tăng theo văn bản
