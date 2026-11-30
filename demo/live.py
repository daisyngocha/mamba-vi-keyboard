"""Phần logic của demo bàn phím, không phụ thuộc Gradio (để test được): chèn từ, giữ ngữ cảnh gõ phím giữa các lần gõ.

LiveContext khác TypingContext (evaluate/common.py) ở chỗ người dùng không chỉ gõ thêm vào cuối: Backspace, bộ gõ
Telex/VNI sửa ký tự cuối ("d" -> "đ", "a" -> "á"), dán cả đoạn, sửa giữa văn bản. LiveContext giữ (logits, state) sau
mỗi ký tự cho `keep` ký tự gần nhất; lần gõ sau tìm phần đầu chung với văn bản cũ, quay lui về ảnh chụp gần nhất rồi
chỉ chạy step() cho phần mới. Kết quả gợi ý giống hệt suggest(model, vocab, text, l_ctx=...) (tests/test_demo.py).

Ngữ cảnh mỗi model (Q15, Q18, Hình 5 figures.ipynb):
- l_ctx = None: giữ toàn bộ văn bản trong trạng thái (Mamba: state cố định 0,45 MB, mỗi phím 1 step bất kể văn bản dài).
- l_ctx = 1024: chỉ nhìn 1.024 ký tự cuối (Transformer: vượt L lúc huấn luyện thì Top-3 rơi từ 60% xuống 16%). Khi văn
  bản dài hơn l_ctx, cửa sổ trượt nên mỗi phím phải nạp lại l_ctx ký tự — đây là chi phí thật của Transformer trên máy.
"""
from __future__ import annotations

import os
import time

import torch

from data.loader import DOC_ID, normalize
from evaluate.suggest import split_prefix, suggest_from_state

word_prefix = split_prefix          # phần từ đang gõ dở (rỗng nếu vừa gõ dấu cách -> chức năng b)


def insert_word(text: str, word: str) -> str:
    """Chèn từ được chọn: (a) thay phần từ đang gõ dở, (b) nối vào sau dấu cách; luôn thêm 1 dấu cách sau từ."""
    if not word:
        return text
    prefix = word_prefix(text)
    return text[: len(text) - len(prefix)] + word + " "


def state_mb(state) -> float:
    """Tổng dung lượng các tensor trong state (KV cache / SSM state), MB."""
    if torch.is_tensor(state):
        return state.numel() * state.element_size() / 2**20
    if isinstance(state, (list, tuple)):
        return sum(state_mb(s) for s in state)
    if isinstance(state, dict):
        return sum(state_mb(s) for s in state.values())
    return 0.0


class LiveContext:
    """Văn bản đang gõ + (logits, state) của model; cập nhật tăng dần theo phần khác với lần gõ trước."""

    def __init__(self, model, vocab, l_ctx: int | None = None, keep: int = 8, max_steps: int = 64):
        """keep: số ảnh chụp state gần nhất giữ lại để quay lui (Backspace, Telex); max_steps: phần mới dài hơn thì
        nạp lại cả chuỗi bằng prefill (dán đoạn văn) thay vì lặp step()."""
        self.model, self.vocab, self.l_ctx, self.keep, self.max_steps = model, vocab, l_ctx, keep, max_steps
        self.device = next(model.parameters()).device
        self.text = ""
        self.hist: list[tuple[int, torch.Tensor, object]] = []      # (số ký tự văn bản, logits (1, V), state)
        self.last_op = ""
        self._prefill("")

    # ---------- nạp ngữ cảnh ----------
    def _window(self, ids: list[int]) -> list[int]:
        return ids[-self.l_ctx:] if self.l_ctx else ids

    @torch.no_grad()
    def _prefill(self, text: str) -> None:
        window = self._window(self.vocab.encode(text)) or [DOC_ID]
        logits, state = self.model.prefill(torch.tensor([window], device=self.device))
        self.text, self.hist = text, [(len(text), logits, state)]
        self.last_op = f"nạp lại {len(window)} ký tự"

    @torch.no_grad()
    def _steps(self, text: str, start: int) -> None:
        _, logits, state = self.hist[-1]
        for i, t in enumerate(self.vocab.encode(text[start:]), start + 1):
            logits, state = self.model.step(torch.tensor([t], device=self.device), state)
            self.hist.append((i, logits, state))
        del self.hist[: -(self.keep + 1)]
        self.text = text
        self.last_op = f"{len(text) - start} step"

    def update(self, new_text: str) -> None:
        """Đưa ngữ cảnh về đúng new_text với ít tính toán nhất."""
        new = normalize(new_text)
        if new == self.text:
            self.last_op = "không đổi"
            return
        if not new or (self.l_ctx and len(new) > self.l_ctx):        # rỗng, hoặc cửa sổ trượt: state cũ không dùng lại
            return self._prefill(new)
        common = len(os.path.commonprefix([self.text, new]))
        while self.hist and self.hist[-1][0] > common:                # quay lui về ảnh chụp ≤ phần đầu chung
            self.hist.pop()
        base = self.hist[-1][0] if self.hist else 0
        # base = 0: ngữ cảnh rỗng là <doc>, còn văn bản đã gõ thì không có <doc> đứng trước (như suggest()) -> nạp lại
        if base == 0 or len(new) - base > self.max_steps:
            return self._prefill(new)
        self._steps(new, base)

    # ---------- gợi ý ----------
    @torch.no_grad()
    def suggest(self, k: int = 3, beam: int = 5, max_word_len: int = 10) -> list[str]:
        _, logits, state = self.hist[-1]
        out = suggest_from_state(self.model, self.vocab, logits, state, split_prefix(self.text), k, beam, max_word_len)
        return [w for w, _ in out]

    def type_and_suggest(self, text: str, k: int = 3) -> dict:
        """1 lần gõ phím: cập nhật ngữ cảnh rồi sinh k gợi ý; trả kèm thời gian (ms) từng phần."""
        t0 = time.perf_counter()
        self.update(text)
        t1 = time.perf_counter()
        words = self.suggest(k) if self.text else []
        t2 = time.perf_counter()
        return {"words": words, "update_ms": (t1 - t0) * 1000, "suggest_ms": (t2 - t1) * 1000,
                "total_ms": (t2 - t0) * 1000, "op": self.last_op, "n_chars": len(self.text),
                "state_mb": state_mb(self.hist[-1][2])}
