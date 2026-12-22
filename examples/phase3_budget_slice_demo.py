"""Phase 3 Demo: Token/Dollar Budget Enforcement, Cache-Aware Compaction & Sub-Agent Slicing.

Shows how `ctxir` prevents 100k-token transcript bloat across a parent coordinator
and 4 specialized sub-agents while preserving shared GPU KV-cache prefixes and
enforcing hard session dollar caps.

Run:
    python examples/phase3_budget_slice_demo.py
"""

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
)


def main() -> None:
    pricing = PricingModel.anthropic_like()
    sim = PrefixCacheSimulator(capacity_tokens=500_000, pricing=pricing)
    ledger = BudgetLedger(max_session_tokens=200_000, max_session_cost_usd=0.25)

    # 1. Build a long parent coordinator context with 18 turns + oversized tool output
    parent = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("fleet-sys", "Enterprise SRE fleet policy & safety rules. " * 140)
        .with_tool_set(
            "mcp-tools",
            [
                ToolDef("kubectl_get", "List Kubernetes objects", {"type": "object"}),
                ToolDef("kubectl_logs", "Fetch pod logs", {"type": "object"}),
                ToolDef("prom_query", "Execute PromQL", {"type": "object"}),
            ],
        )
        .with_memory_slice(
            "rb-kv-cache",
            "Runbook: Diagnosing GPU KV-cache evictions and prefix misses. " * 45,
            Provenance("kb://kv-cache", version="v4", ttl_secs=3600, scope="infra"),
        )
        .with_memory_slice(
            "rb-billing",
            "Billing tier limits and tenant quota escalation notes. " * 30,
            Provenance("kb://billing", version="v2", ttl_secs=60, scope="billing"),
        )
    )

    for i in range(18):
        if i % 5 == 0:
            parent = parent.with_turn(
                f"tool-{i}",
                "tool",
                f"[pod-log-{i}] ERROR timeout connecting to upstream\n" * 80,
                tool_call_id=f"call-{i}",
                name="kubectl_logs",
            )
        else:
            parent = parent.with_turn(
                f"turn-{i}",
                "user" if i % 2 == 0 else "assistant",
                f"Investigation step {i}: analyzing cluster latency and KV pressure. " * 18,
            )

    policy = BudgetPolicy(max_tokens=5_000, max_cost_usd=0.020, min_recent_turns=4)
    before_check = parent.check_budget(policy, pricing)
    print(f"Parent before compaction: {before_check}")

    # 2. Compact parent using TruncateToolOutputs + CheckpointBatch
    compacted = parent.compact(
        policy,
        CompactionStrategy.truncate_tool_outputs(max_tool_output_chars=160, keep_recent=4),
        pricing,
    )
    print(
        f"Parent after compaction : {compacted.before_tokens:,} -> {compacted.after_tokens:,} tokens "
        f"(saved {compacted.tokens_saved:,}, preserved {compacted.preserved_prefix_blocks} prefix blocks, "
        f"within_budget={compacted.within_budget})"
    )

    # Warm the cache with the compacted parent coordinator request
    coord_res = sim.eval_request(compacted.frame)
    ledger.record_sim_result(coord_res)

    # 3. Slice lean sub-agent frames that share the parent's PinnedPrefix + ToolSet + MemorySlice
    subagent_tasks = [
        ("gpu-agent", "Check GPU HBM pressure and vLLM prefix cache hit rate."),
        ("net-agent", "Inspect Envoy AI Gateway upstream 5xx rates."),
        ("k8s-agent", "Check pod restarts and node eviction pressure."),
        ("db-agent", "Verify metadata store P99 query latency."),
    ]
    print("\nSub-Agent Context Slicing (vs uncompacted parent):")
    for name, task in subagent_tasks:
        sliced = parent.slice_for_subagent(
            SlicePolicy(
                inherit_through="memory_slice",
                recent_turns=2,
                include_handoff_summary=True,
                max_handoff_chars=400,
                task_prompt=task,
                task_block_id=f"{name}-task",
            )
        )
        sim_res = sim.eval_request(sliced.frame)
        ledger.record_sim_result(sim_res)
        print(
            f"  {name:<10} | {sliced.parent_tokens:>6,} -> {sliced.slice_tokens:>5,} tok "
            f"(-{sliced.token_reduction_pct:4.1f}%) | "
            f"KV cache hit: {sim_res.cache_hit_ratio * 100:5.1f}% | "
            f"cost: ${sim_res.actual_cost_usd:.5f} (saved ${sim_res.saved_usd:.5f})"
        )

    print(
        f"\nSession Ledger: {ledger.request_count} requests | "
        f"{ledger.total_tokens:,} total tok ({ledger.total_cached_tokens:,} cached) | "
        f"${ledger.total_cost_usd:.5f} spent | "
        f"${ledger.remaining_cost_usd:.5f} remaining (exceeded={ledger.is_exceeded})"
    )


if __name__ == "__main__":
    main()
