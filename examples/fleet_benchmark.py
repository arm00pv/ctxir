"""Benchmark comparing a naive multi-agent fleet vs. ctxir on a shared KV-cache cluster."""

from ctxir import ContextFrame, PricingModel, ToolDef, compare_workloads, lint_sequence


def main() -> None:
    system_prompt = (
        "You are an autonomous SRE agent operating on a multi-tenant Kubernetes cluster. "
        "Follow strict read-before-write verification and cite telemetry evidence.\n"
    ) * 40

    tools = [
        ToolDef(
            "kubectl_describe",
            "Describe a Kubernetes resource",
            {"type": "object", "properties": {"kind": {"type": "string"}, "name": {"type": "string"}}},
        ),
        ToolDef(
            "prom_query",
            "Execute a PromQL query against Prometheus",
            {"type": "object", "properties": {"expr": {"type": "string"}}},
        ),
        ToolDef(
            "loki_logs",
            "Fetch structured logs from Loki",
            {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}},
        ),
    ]

    shared_root = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", system_prompt)
        .with_tool_set("mcp", tools)
        .with_memory_slice("runbook-oom", "OOMKilled remediation runbook...\n" * 60)
        .with_memory_slice("cluster-map", "Service dependency graph...\n" * 60)
    )

    naive_workload = []
    ctxir_workload = []

    agents = 20
    turns = 5

    for agent_id in range(agents):
        agent_frame = shared_root.fork_through("memory_slice")
        for turn in range(turns):
            ts = f"2026-12-22T15:{agent_id:02d}:{turn:02d}Z"

            naive = (
                ContextFrame()
                .with_pinned_prefix("sys", f"Current UTC time: {ts}\n{system_prompt}")
                .with_tool_set("mcp", list(reversed(tools)) if turn % 2 else tools)
                .with_memory_slice("runbook-oom", "OOMKilled remediation runbook...\n" * 60)
                .with_memory_slice("cluster-map", "Service dependency graph...\n" * 60)
            )
            for t in range(turn + 1):
                naive = naive.with_turn(
                    f"a{agent_id}-u{t}", "user", f"Agent {agent_id} investigating alert step {t}"
                )
            naive_workload.append(naive)

            agent_frame = agent_frame.with_turn(
                f"a{agent_id}-u{turn}", "user", f"Agent {agent_id} investigating alert step {turn}"
            ).upsert_ephemeral("clock", ts)
            ctxir_workload.append(agent_frame)

    print("=== Static Lint Check ===")
    print("Naive frame lint:", naive_workload[0].lint())
    print("ctxir frame lint:", ctxir_workload[0].lint())
    print("Naive sequence lint (agent 0):", lint_sequence(naive_workload[:turns]))
    print("ctxir sequence lint (agent 0):", lint_sequence(ctxir_workload[:turns]))

    for label, pricing in [
        ("Self-hosted vLLM / llm-d cluster", PricingModel.vllm_cluster()),
        ("Frontier API (Anthropic-like)", PricingModel.anthropic_like()),
        ("Frontier API (OpenAI-like)", PricingModel.openai_like()),
    ]:
        cmp = compare_workloads(naive_workload, ctxir_workload, capacity_tokens=1_000_000, pricing=pricing)
        print(f"\n=== {label} ({agents} agents x {turns} turns = {agents * turns} calls) ===")
        print(f"  Baseline KV-cache hit ratio : {cmp.baseline.overall_hit_ratio * 100:5.1f}%")
        print(f"  ctxir    KV-cache hit ratio : {cmp.optimized.overall_hit_ratio * 100:5.1f}%")
        print(f"  Prefill tokens saved        : {cmp.prefill_tokens_saved:,}")
        print(f"  Baseline cost               : ${cmp.baseline.total_actual_cost_usd:.4f}")
        print(f"  ctxir    cost               : ${cmp.optimized.total_actual_cost_usd:.4f}")
        print(f"  Cost reduction              : {cmp.cost_reduction_pct:5.1f}%")


if __name__ == "__main__":
    main()
