import pytest

from ctxir import (
    BudgetLedger,
    BudgetPolicy,
    CompactionStrategy,
    ContextFrame,
    PrefixCacheSimulator,
    PricingModel,
    Provenance,
    SlicePolicy,
    ToolDef,
    check_budget,
    compact_frame,
    slice_for_subagent,
)


def _sample_tools():
    return [
        ToolDef(
            "kubectl_get",
            "List k8s objects",
            {"type": "object", "properties": {"kind": {"type": "string"}}},
        ),
        ToolDef(
            "sql_query",
            "Run read-only SQL",
            {"type": "object", "properties": {"sql": {"type": "string"}}},
        ),
    ]


def test_budget_check_with_cached_baseline_and_stratum_limits():
    base = ContextFrame().with_pinned_prefix("sys", "S" * 5000)
    frame = base.with_turn("u1", "user", "Analyze metrics " * 40)

    policy = BudgetPolicy(
        max_tokens=1100,
        max_stratum_tokens={"turn": 100},
    )
    pricing = PricingModel.anthropic_like()

    cold = frame.check_budget(policy, pricing)
    assert not cold.within_budget
    assert cold.cached_prefix_tokens == 0
    kinds = {v.kind for v in cold.violations}
    assert "total_tokens_exceeded" in kinds
    assert "stratum_tokens_exceeded" in kinds

    warm = check_budget(frame, policy, pricing, cached_baseline=base)
    assert warm.cached_prefix_tokens > 1024
    assert warm.estimated_cost_usd < cold.estimated_cost_usd


def test_compaction_strategies_preserve_prefix_and_satisfy_budget():
    frame = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", "Fleet instructions. " * 60)
        .with_tool_set("mcp", _sample_tools())
        .with_memory_slice("stale", "Old doc. " * 80, Provenance("kb://old", ttl_secs=60))
        .with_memory_slice("fresh", "Fresh doc.", Provenance("kb://fresh", ttl_secs=3600))
    )
    for i in range(8):
        if i == 2:
            frame = frame.with_turn(
                f"t{i}",
                "tool",
                "STDOUT LINE\n" * 250,
                tool_call_id="call-2",
                name="kubectl_get",
            )
        else:
            frame = frame.with_turn(f"t{i}", "user", f"Turn {i} details " + ("X" * 260))

    policy = BudgetPolicy(max_tokens=950, min_recent_turns=2)
    pricing = PricingModel.openai_like()

    # 1. CheckpointBatch preserves pinned + tools + memory prefix
    batch = frame.compact(policy, CompactionStrategy.checkpoint_batch(batch_size=3, keep_recent=2), pricing)
    assert batch.within_budget
    assert batch.preserved_prefix_blocks >= 4  # sys, mcp, fresh, stale
    assert batch.tokens_saved > 0

    # 2. SummarizeOldestTurns emits a deterministic digest and passes linter without errors
    summarized = compact_frame(
        frame,
        policy,
        CompactionStrategy.summarize_oldest_turns(
            keep_recent=2, summary_block_id="digest-1", max_summary_chars=300
        ),
        pricing,
    )
    assert summarized.summary_block_id == "digest-1"
    assert summarized.preserved_prefix_blocks >= 4
    assert not summarized.frame.lint().has_errors

    # 3. TruncateToolOutputs trims huge tool output first
    trunc = frame.compact(
        policy,
        CompactionStrategy.truncate_tool_outputs(max_tool_output_chars=120, keep_recent=2),
        pricing,
    )
    assert "t2" in trunc.truncated_block_ids
    assert trunc.tokens_saved > 400

    # 4. PruneMemoryThenTurns drops TTL-expired memory slice first
    pruned = frame.compact(
        policy,
        CompactionStrategy.prune_memory_then_turns(keep_recent_turns=2, elapsed_secs=120),
        pricing,
    )
    assert "stale" in pruned.dropped_block_ids


def test_subagent_slicing_cuts_transcript_and_preserves_kv_prefix():
    parent = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", "Shared fleet specification. " * 140)
        .with_tool_set("mcp", _sample_tools())
        .with_memory_slice("m-infra", "Infra runbook. " * 60, Provenance("kb://infra", scope="infra"))
        .with_memory_slice("m-billing", "Billing secrets. " * 40, Provenance("kb://bill", scope="billing"))
    )
    for i in range(20):
        parent = parent.with_turn(f"u{i}", "user", f"Parent turn {i}: " + ("Y" * 500))

    # Full prefix-sharing slice (inherits sys + mcp + all memory)
    shared_slice = parent.slice_for_subagent(
        SlicePolicy(
            inherit_through="memory_slice",
            recent_turns=2,
            include_handoff_summary=True,
            task_prompt="Check GPU KV-cache hit rates.",
        )
    )
    assert shared_slice.prefix_cache_preserved
    assert shared_slice.shared_prefix_blocks == 4  # sys + mcp + m-billing + m-infra
    assert shared_slice.parent_prefix_hit_ratio > 0.60
    assert shared_slice.token_reduction_pct > 50.0
    assert "subagent-handoff" in shared_slice.included_block_ids
    assert "subagent-task" in shared_slice.included_block_ids

    # Scoped/restricted slice enforces tenant memory scopes and tool allowlist
    scoped_slice = slice_for_subagent(
        parent,
        SlicePolicy(
            allowed_tools=["kubectl_get"],
            allowed_memory_scopes=["infra"],
            include_unscoped_memory=False,
            task_prompt="List pods in default namespace.",
        ),
    )
    assert "m-infra" in scoped_slice.included_block_ids
    assert "m-billing" in scoped_slice.omitted_block_ids
    assert scoped_slice.shared_prefix_blocks == 1  # sys still matches parent


def test_budget_ledger_tracks_simulator_spend_and_enforces_cap():
    sim = PrefixCacheSimulator(capacity_tokens=200_000, pricing=PricingModel.anthropic_like())
    ledger = BudgetLedger(max_session_tokens=6_000, max_session_cost_usd=0.05)

    base = ContextFrame().with_pinned_prefix("sys", "A" * 6000)
    f1 = base.with_turn("u1", "user", "First turn")
    f2 = f1.with_turn("u2", "user", "Second turn")
    f3 = f2.with_turn("u3", "user", "Third turn")
    f4 = f3.with_turn("u4", "user", "Fourth turn")

    ledger.record_sim_result(sim.eval_request(f1))
    ledger.record_sim_result(sim.eval_request(f2))
    assert not ledger.is_exceeded
    assert ledger.total_cached_tokens > 1000
    assert ledger.request_count == 2

    # Exceeding max_session_tokens raises ValueError
    with pytest.raises(ValueError, match="budget exceeded"):
        ledger.record_sim_result(sim.eval_request(f3))
        ledger.record_sim_result(sim.eval_request(f4))
    assert ledger.is_exceeded


def test_phase3_validation_errors():
    with pytest.raises(ValueError, match="max_cost_usd"):
        BudgetPolicy(max_cost_usd=-0.01)

    with pytest.raises(ValueError, match="batch_size"):
        CompactionStrategy.checkpoint_batch(batch_size=0)

    with pytest.raises(ValueError, match="invalid stratum"):
        SlicePolicy(inherit_through="bad_stratum")
