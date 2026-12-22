import pytest

from ctxir import ContextFrame, Provenance, ToolDef


def test_stratum_canonical_ordering():
    frame = (
        ContextFrame()
        .with_ephemeral("clock", "2026-12-22T15:00:00Z")
        .with_turn("u1", "user", "Summarize cluster status")
        .with_memory_slice(
            "mem-1",
            "Cluster uses vLLM + llm-d.",
            Provenance("kb://infra", version="v2", scope="platform"),
        )
        .with_tool_set(
            "tools",
            [
                ToolDef("kubectl_get", "List k8s objects", {"type": "object"}),
            ],
        )
        .with_pinned_prefix("sys", "You are an infrastructure assistant.")
    )

    assert frame.ordered_strata() == [
        "pinned_prefix",
        "tool_set",
        "memory_slice",
        "turn",
        "ephemeral",
    ]
    assert frame.ordered_block_ids() == ["sys", "tools", "mem-1", "u1", "clock"]
    assert len(frame) == 5


def test_shuffled_mcp_tools_and_schema_keys_keep_100_percent_cache_hit():
    tools_a = [
        ToolDef(
            "write_file",
            "Write file content",
            {
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
            },
        ),
        ToolDef(
            "read_file",
            "Read file content\r\n",
            {"properties": {"path": {"type": "string"}}, "type": "object"},
        ),
    ]

    tools_b = [
        ToolDef(
            "read_file",
            "Read file content\n",
            {"type": "object", "properties": {"path": {"type": "string"}}},
        ),
        ToolDef(
            "write_file",
            "Write file content",
            {
                "properties": {
                    "content": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["path", "content"],
                "type": "object",
            },
        ),
    ]

    frame_a = ContextFrame().with_pinned_prefix("sys", "Base rules").with_tool_set("mcp", tools_a)
    frame_b = ContextFrame().with_pinned_prefix("sys", "Base rules").with_tool_set("mcp", tools_b)

    assert frame_a.root_prefix_hash() == frame_b.root_prefix_hash()
    match = frame_a.compare_prefix(frame_b)
    assert match.matched_blocks == 2
    assert match.prefix_hit_ratio == pytest.approx(1.0)
    assert match.first_divergence is None


def test_ephemeral_update_never_busts_stable_prefix():
    base = (
        ContextFrame()
        .with_pinned_prefix("sys", "S" * 4000)
        .with_turn("t1", "user", "Check GPU utilization")
        .with_ephemeral("clock", "2026-12-22T15:00:00Z")
    )
    next_turn = base.upsert_ephemeral("clock", "2026-12-22T15:00:30Z")

    assert base.stable_prefix_hash() == next_turn.stable_prefix_hash()
    match = base.compare_prefix(next_turn)
    assert match.matched_blocks == 2
    assert match.prefix_hit_ratio > 0.95
    assert match.first_divergence is not None
    assert match.first_divergence.index == 2
    assert match.first_divergence.right_stratum == "ephemeral"
    assert match.first_divergence.reason == "block_content_changed"


def test_subagent_fork_preserves_shared_prefix():
    parent = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", "Fleet instructions")
        .with_tool_set("tools", [ToolDef("query", "Run query", {"type": "object"})])
        .with_memory_slice("doc-b", "Runbook B")
        .with_memory_slice("doc-a", "Runbook A")
        .with_turn("p1", "user", "Root investigation")
    )

    subagent = parent.fork_through("memory_slice").with_turn(
        "c1", "user", "Check database latency"
    )

    assert parent.ordered_block_ids()[:4] == ["sys", "tools", "doc-a", "doc-b"]
    match = parent.compare_prefix(subagent)
    assert match.matched_blocks == 4
    assert match.first_divergence is not None
    assert match.first_divergence.index == 4
    assert match.first_divergence.reason == "block_order_or_id_changed"


def test_validation_errors():
    with pytest.raises(ValueError, match="duplicate block id"):
        ContextFrame().with_pinned_prefix("sys", "a").with_pinned_prefix("sys", "b")

    with pytest.raises(ValueError, match="duplicate tool name"):
        ContextFrame().with_tool_set(
            "tools",
            [ToolDef("dup", "a", {}), ToolDef("dup", "b", {})],
        )

    with pytest.raises(ValueError, match="invalid role"):
        ContextFrame().with_turn("t1", "invalid_role", "hi")
