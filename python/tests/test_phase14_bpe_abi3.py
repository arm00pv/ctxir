"""Phase 14 tests: Zero-dependency Rust BpeTokenizer (.tiktoken & ranks) and v0.3.0 / abi3."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

import ctxir
from ctxir import BpeTokenizer, ContextFrame


def _make_tiktoken_table(entries: list[tuple[bytes, int]]) -> str:
    return "\n".join(
        f"{base64.b64encode(tok).decode('ascii')} {rank}" for tok, rank in entries
    )


def test_bpe_tokenizer_from_tiktoken_str_file_and_ranks(tmp_path: Path) -> None:
    major, minor, _ = (int(x) for x in ctxir.__version__.split(".")[:3])
    assert (major, minor) >= (0, 3)

    vocab: list[tuple[bytes, int]] = [
        (b"c", 0),
        (b"t", 1),
        (b"x", 2),
        (b"i", 3),
        (b"r", 4),
        (b" ", 5),
        (b"k", 6),
        (b"v", 7),
        (b"ct", 10),
        (b"ctx", 11),
        (b"ir", 12),
        (b"ctxir", 13),
        (b" kv", 14),
    ]
    tiktoken_str = _make_tiktoken_table(vocab)

    bpe_str = BpeTokenizer.from_tiktoken_str("demo_bpe", tiktoken_str, per_block_overhead=3)
    assert bpe_str.name == "demo_bpe"
    assert bpe_str.vocab_size == len(vocab)
    assert bpe_str.per_block_overhead == 3

    tokens = bpe_str.encode("ctxir kv")
    assert tokens == [13, 14]
    assert bpe_str.decode(tokens) == b"ctxir kv"
    assert bpe_str.decode_utf8(tokens) == "ctxir kv"
    assert bpe_str.count_text("ctxir kv") == 2

    # File loading roundtrip
    vocab_file = tmp_path / "mini.tiktoken"
    vocab_file.write_text(tiktoken_str, encoding="utf-8")
    bpe_file = BpeTokenizer.from_tiktoken_file("file_bpe", str(vocab_file), per_block_overhead=2)
    assert bpe_file.encode("ctxir kv") == [13, 14]

    # Dict-of-ranks loading (same shape as `tiktoken.Encoding._mergeable_ranks`)
    bpe_dict = BpeTokenizer.from_ranks("dict_bpe", dict(vocab), per_block_overhead=1)
    assert bpe_dict.encode("ctxir kv") == [13, 14]

    # Native ContextFrame integration via both `.count_frame()` and `frame.count_tokens(profile=bpe)`
    frame = (
        ContextFrame()
        .with_pinned_prefix("sys", "ctxir kv")
        .with_turn("u1", "user", "ctxir")
    )
    rep1 = bpe_str.count_frame(frame)
    rep2 = frame.count_tokens(profile=bpe_str)
    rep3 = frame.count_tokens(counter=bpe_str)

    assert rep1.profile == "demo_bpe"
    assert rep1.block_tokens == [("sys", 5), ("u1", 4)]
    assert rep1.total_tokens == 9
    assert rep2.total_tokens == 9
    assert rep3.total_tokens == 9


def test_bpe_tokenizer_validation_errors() -> None:
    with pytest.raises(ValueError):
        BpeTokenizer.from_tiktoken_str("bad", "")
    with pytest.raises(ValueError):
        BpeTokenizer.from_tiktoken_str("bad", "!!! 0")
    with pytest.raises(ValueError):
        BpeTokenizer.from_ranks("empty", {})
