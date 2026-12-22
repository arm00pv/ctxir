import pytest

from ctxir import (
    ContextFrame,
    PrefixCacheSimulator,
    PricingModel,
    ToolDef,
    compare_workloads,
    lint_sequence,
)


def test_static_linter_catches_volatile_metadata_in_pinned_prefix():
    bad = ContextFrame().with_pinned_prefix(
        "sys",
        "now=2026-12-22T15:00:00Z trace=550e8400-e29b-41d4-a716-446655440000 request_id=req-99",
    )
    report = bad.lint()
    assert report.has_errors
    assert not report.is_clean
    codes = {f.code for f in report.findings}
    assert "volatile_timestamp_in_stable_stratum" in codes
    assert "volatile_uuid_in_stable_stratum" in codes
    assert "volatile_request_marker_in_stable_stratum" in codes
    assert report.count_by_severity("error") == 1


def test_static_linter_clean_when_volatile_metadata_is_ephemeral():
    good = (
        ContextFrame()
        .with_pinned_prefix("sys", "You are a Kubernetes SRE agent.")
        .with_turn("u1", "user", "Check pod restarts")
        .with_ephemeral(
            "meta",
            "now=2026-12-22T15:00:00Z request_id=550e8400-e29b-41d4-a716-446655440000",
        )
    )
    report = good.lint()
    assert report.is_clean
    assert not report.has_errors


def test_sequence_linter_detects_prefix_mutation_vs_append_only():
    f0 = (
        ContextFrame()
        .with_pinned_prefix("sys", "System prompt v1 (15:00)")
        .with_turn("u1", "user", "Step 1")
    )
    f1_bad = (
        ContextFrame()
        .with_pinned_prefix("sys", "System prompt v1 (15:01)")
        .with_turn("u1", "user", "Step 1")
        .with_turn("a1", "assistant", "Done")
    )
    bad_seq = lint_sequence([f0, f1_bad])
    assert bad_seq.has_errors
    assert bad_seq.transitions_checked == 1
    assert bad_seq.wasted_prefill_tokens > 0
    assert bad_seq.findings[0].code == "stable_prefix_mutated"

    f1_good = f0.with_turn("a1", "assistant", "Done")
    good_seq = lint_sequence([f0, f1_good])
    assert not good_seq.has_errors
    assert good_seq.wasted_prefill_tokens == 0
    assert good_seq.average_prefix_hit_ratio > 0.5

    e0 = (
        ContextFrame()
        .with_pinned_prefix("sys", "Stable rules")
        .with_turn("u1", "user", "Step 1")
        .upsert_ephemeral("clock", "2026-12-22T15:00:00Z")
    )
    e1 = e0.with_turn("u2", "user", "Step 2").upsert_ephemeral("clock", "2026-12-22T15:00:05Z")
    e_seq = lint_sequence([e0, e1])
    assert not e_seq.has_errors
    assert len(e_seq.findings) == 0
    assert e_seq.wasted_prefill_tokens == 0


def test_multi_agent_simulator_comparison_proves_cost_and_prefill_savings():
    system_prompt = "Shared platform SRE instructions and safety guardrails. " * 120
    tools = [
        ToolDef("kubectl_get", "List Kubernetes resources", {"type": "object"}),
        ToolDef("prom_query", "Run PromQL query", {"type": "object"}),
    ]
    shared_root = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", system_prompt)
        .with_tool_set("mcp", tools)
        .with_memory_slice("runbook-a", "Runbook details for OOMKilled pods. " * 60)
    )

    naive_workload = []
    ctxir_workload = []

    for agent_id in range(8):
        agent_frame = shared_root.fork_through("memory_slice")
        for turn in range(4):
            ts = f"2026-12-22T15:{agent_id:02d}:{turn:02d}Z"

            # Naive pattern: dynamic timestamp inside system prompt + shuffled tools.
            naive = (
                ContextFrame()
                .with_pinned_prefix("sys", f"Current time: {ts}\n{system_prompt}")
                .with_tool_set("mcp", list(reversed(tools)) if turn % 2 else tools)
                .with_memory_slice("runbook-a", "Runbook details for OOMKilled pods. " * 60)
            )
            for t in range(turn + 1):
                naive = naive.with_turn(f"a{agent_id}-u{t}", "user", f"Investigate step {t}")
            naive_workload.append(naive)

            # ctxir pattern: shared stable prefix + ephemeral clock at tail.
            agent_frame = agent_frame.with_turn(
                f"a{agent_id}-u{turn}", "user", f"Investigate step {turn}"
            ).upsert_ephemeral("clock", ts)
            ctxir_workload.append(agent_frame)

    cmp = compare_workloads(
        naive_workload,
        ctxir_workload,
        capacity_tokens=500_000,
        pricing=PricingModel.anthropic_like(),
    )

    assert cmp.baseline.overall_hit_ratio == pytest.approx(0.0)
    assert cmp.optimized.overall_hit_ratio > 0.90
    assert cmp.prefill_tokens_saved > 50_000
    assert cmp.cost_reduction_pct > 75.0
    assert cmp.usd_saved > 0.0


def test_simulator_tracks_lru_evictions_under_small_kv_capacity():
    sim = PrefixCacheSimulator(capacity_tokens=100, pricing=PricingModel.vllm_cluster())
    f1 = ContextFrame().with_pinned_prefix("p1", "A" * 240)
    f2 = ContextFrame().with_pinned_prefix("p2", "B" * 240)

    r1 = sim.eval_request(f1)
    r2 = sim.eval_request(f2)
    r3 = sim.eval_request(f1)

    assert r1.evictions == 0
    assert r2.evictions >= 1
    assert r3.cached_tokens == 0
    assert sim.resident_tokens <= sim.capacity_tokens
