"""Phase 14 Demo: Zero-Dependency Rust BPE Tokenizer (.tiktoken / rank dicts) & abi3-py310."""

from __future__ import annotations

import base64

import ctxir
from ctxir import BpeTokenizer, ContextFrame


def main() -> None:
    print(f"=== Phase 14: Native Rust BPE Tokenizer & Universal abi3 Demo (ctxir {ctxir.__version__}) ===")

    # Minimal .tiktoken-formatted vocabulary table (<base64_token> <rank>)
    raw_entries = [
        (b"c", 0),
        (b"a", 1),
        (b"c", 0),
        (b"h", 2),
        (b"e", 3),
        (b" ", 4),
        (b"s", 5),
        (b"f", 6),
        (b"ca", 10),
        (b"ch", 11),
        (b"che", 12),
        (b"cache", 13),
        (b" sa", 14),
        (b" saf", 15),
        (b" safe", 16),
    ]
    tiktoken_text = "\n".join(
        f"{base64.b64encode(tok).decode('ascii')} {rank}" for tok, rank in raw_entries
    )

    bpe = BpeTokenizer.from_tiktoken_str("demo_tiktoken", tiktoken_text, per_block_overhead=4)
    sample = "cache safe"
    ids = bpe.encode(sample)
    roundtrip = bpe.decode_utf8(ids)
    print(f"Encoded {sample!r} -> {ids} -> decoded={roundtrip!r}")

    frame = (
        ContextFrame()
        .with_pinned_prefix("sys", "cache safe")
        .with_turn("u1", "user", "cache")
    )
    report = frame.count_tokens(profile=bpe)
    print(
        f"ContextFrame exact BPE count (profile={report.profile}): "
        f"total={report.total_tokens}, blocks={report.block_tokens}"
    )


if __name__ == "__main__":
    main()
