import json
import pytest

from ctxir import ContextFrame, TokenizerProfile, ToolDef
from ctxir.cli import main as cli_main


def test_context_frame_json_snapshot_roundtrip():
    frame = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", "Immutable fleet prompt.")
        .with_tool_set("mcp", [ToolDef("ping", "Ping host", {"type": "object"})])
        .with_memory_slice("m1", "Runbook content.")
        .with_turn("u1", "user", "Check latency")
        .with_ephemeral("clock", "2026-12-22T15:00:00Z")
    )

    raw = frame.to_json(pretty=True)
    restored = ContextFrame.from_json(raw)
    assert restored == frame
    assert restored.root_prefix_hash() == frame.root_prefix_hash()


def test_calibrated_tokenizer_profiles_and_python_callable_hook():
    frame = (
        ContextFrame()
        .with_pinned_prefix("sys", "The quick brown fox jumps over the lazy dog.")
        .with_turn("u1", "user", "Check pod restarts right now.")
    )

    cl100k = frame.count_tokens("openai_cl100k")
    claude = frame.count_tokens(TokenizerProfile.anthropic_claude())
    custom = frame.count_tokens(TokenizerProfile.custom(chars_per_token=3.0, per_block_overhead=2))

    assert cl100k.profile == "openai_cl100k"
    assert len(cl100k.block_tokens) == 2
    assert cl100k.total_tokens == sum(n for _, n in cl100k.block_tokens)
    assert claude.total_tokens >= cl100k.total_tokens
    assert custom.profile == "custom"

    # Callable returning int (e.g., word count)
    word_rep = frame.count_tokens(counter=lambda s: len(s.split()), per_block_overhead=0)
    assert word_rep.profile == "callable"
    assert word_rep.total_tokens == 14

    # Callable returning sequence of token IDs (tiktoken.encode style!)
    bpe_like = frame.count_tokens(counter=lambda s: list(s.encode("utf-8")), per_block_overhead=1)
    assert bpe_like.total_tokens == len("The quick brown fox jumps over the lazy dog.") + len(
        "Check pod restarts right now."
    ) + 2


def test_python_cli_lint_diff_sim_compile_and_tokens(tmp_path, capsys):
    bad = ContextFrame().with_pinned_prefix("sys", "now=2026-12-22T15:00:00Z bad prompt")
    good_a = (
        ContextFrame()
        .with_pinned_prefix("sys", "Clean immutable system prompt. " * 20)
        .with_turn("u1", "user", "Step 1")
    )
    good_b = good_a.with_turn("u2", "user", "Step 2").upsert_ephemeral(
        "clock", "2026-12-22T15:01:00Z"
    )

    bad_path = tmp_path / "bad.json"
    a_path = tmp_path / "a.json"
    b_path = tmp_path / "b.json"
    trace_path = tmp_path / "trace.json"

    bad_path.write_text(bad.to_json(pretty=True), encoding="utf-8")
    a_path.write_text(good_a.to_json(pretty=True), encoding="utf-8")
    b_path.write_text(good_b.to_json(pretty=True), encoding="utf-8")
    trace_path.write_text(
        json.dumps([json.loads(good_a.to_json()), json.loads(good_b.to_json())]),
        encoding="utf-8",
    )

    # lint --fail-on-error catches volatile timestamp and exits 2
    assert cli_main(["lint", str(bad_path), "--fail-on-error", "--json"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["has_errors"] is True

    # clean trace exits 0
    assert cli_main(["lint", str(trace_path), "--fail-on-error", "--json"]) == 0
    _ = capsys.readouterr()

    # diff shows prefix hit ratio
    assert cli_main(["diff", str(a_path), str(b_path), "--json"]) == 0
    diff_out = json.loads(capsys.readouterr().out)
    assert diff_out["matched_blocks"] == 2
    assert diff_out["prefix_hit_ratio"] > 0.7

    # sim evaluates trace
    assert cli_main(["sim", str(trace_path), "--pricing", "vllm", "--json"]) == 0
    sim_out = json.loads(capsys.readouterr().out)
    assert sim_out["total_requests"] == 2
    assert sim_out["overall_hit_ratio"] > 0.4

    # compile emits wire JSON
    assert cli_main(["compile", str(b_path), "--provider", "anthropic", "--model", "claude-sonnet"]) == 0
    comp_out = json.loads(capsys.readouterr().out)
    assert comp_out["model"] == "claude-sonnet"
    assert comp_out["system"][0]["cache_control"]["type"] == "ephemeral"

    # tokens prints profile counts
    assert cli_main(["tokens", str(b_path), "--profile", "openai_cl100k", "--json"]) == 0
    tok_out = json.loads(capsys.readouterr().out)
    assert tok_out["profile"] == "openai_cl100k"
    assert tok_out["total_tokens"] > 0


def test_phase6_validation_errors():
    with pytest.raises(ValueError, match="chars_per_token"):
        TokenizerProfile.custom(chars_per_token=0.0)

    with pytest.raises(ValueError, match="invalid tokenizer profile"):
        ContextFrame().count_tokens("unknown_profile")
