"""Phase 8 Empirical Effectiveness Benchmark: Naive vs. `ctxir` with Real Streaming TTFT.

Directly measures the real-world effectiveness of `ctxir` across two workloads:
  1. Multi-turn prefix reuse (3 turns with a ~1,800-token system+runbook prefix):
     - Naive: injects live timestamp at the TOP of the system prompt (busts KV cache every turn)
     - ctxir: keeps system+runbook immutable and updates live timestamp in `Ephemeral` tail
     Measures real streaming Time-To-First-Token (`ttft_ms`) and total `latency_ms`!
  2. Multi-agent fan-out (3 parallel sub-agents spawned from a bloated 16-turn parent):
     - Naive: forwards uncompacted parent transcript to each sub-agent
     - ctxir: `fan_out_subagents` with `SlicePolicy` preserving shared KV-cache prefix

Run offline (CI-safe mock):
    python examples/phase8_live_effectiveness_benchmark.py

Run live against native Windows Ollama (`http://127.0.0.1:11434`, `lfm3-omni:latest`):
    python examples/phase8_live_effectiveness_benchmark.py --live-ollama
"""

from __future__ import annotations

import argparse

from ctxir import (
    CompileOptions,
    ContextFrame,
    EscalationPolicy,
    EscalationRouter,
    ExecutionBudget,
    ExecutionTracker,
    MockHttpTransport,
    ModelCandidate,
    PricingModel,
    Provenance,
    ProviderEndpoint,
    SubAgentTask,
    TraceRecorder,
    execute_compiled_stream,
    fan_out_subagents,
)

LARGE_SYSTEM_SPEC = (
    "You are an autonomous Kubernetes and GPU inference reliability engineer. "
    "Follow strict read-before-write safety checks, verify pod events, inspect "
    "vLLM prefix-cache hit ratios, check HBM memory pressure, evaluate Envoy AI "
    "Gateway tail latency, and reply concisely in one sentence. "
) * 35  # ~1,750 tokens

RUNBOOK_BODY = (
    "Runbook Policy: When KV-cache utilization exceeds 95% alongside OOMKilled events, "
    "classify as high severity, check max_model_len and swap_space, verify prefix "
    "hashing stability across replicas, and avoid injecting volatile timestamps above "
    "the system prompt. "
) * 18


def main() -> None:
    parser = argparse.ArgumentParser(description="ctxir Phase 8 empirical effectiveness benchmark")
    parser.add_argument("--live-ollama", action="store_true", help="Run live against 127.0.0.1:11434")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="lfm3-omni:latest")
    args = parser.parse_args()

    endpoint = ProviderEndpoint.ollama(base_url=args.ollama_url)
    transport = (
        None
        if args.live_ollama
        else MockHttpTransport(
            lambda _u, _h, p: {
                "choices": [{"message": {"content": "High severity: inspect KV cache pressure."}}],
                "usage": {
                    "prompt_tokens": sum(len(str(m.get("content", ""))) for m in p.get("messages", [])) // 4,
                    "completion_tokens": 12,
                },
            }
        )
    )

    print(f"=== Benchmark 1: Multi-Turn Streaming TTFT ({'LIVE Ollama' if args.live_ollama else 'Offline Mock'}, model={args.model}) ===")
    questions = [
        "Pod vllm-worker-1 hit 98% KV pressure. One sentence recommendation?",
        "Now vllm-worker-2 also hit 97% KV pressure. One sentence recommendation?",
        "Now vllm-worker-3 OOMKilled. One sentence recommendation?",
    ]

    # 1A. Naive: volatile timestamp at TOP of system prompt on every turn (busts KV cache!)
    naive_ttfts = []
    naive_totals = []
    for idx, q in enumerate(questions):
        ts = f"2026-12-22T15:0{idx}:00Z"
        naive_frame = (
            ContextFrame()
            .with_pinned_prefix("sys", f"Current UTC time: {ts}\n{LARGE_SYSTEM_SPEC}")
            .with_memory_slice("rb", RUNBOOK_BODY)
            .with_turn(f"u{idx}", "user", q)
        )
        compiled = naive_frame.compile("vllm", CompileOptions(args.model, max_tokens=48))
        resp = execute_compiled_stream(compiled, endpoint, transport=transport)
        naive_ttfts.append(resp.ttft_ms or resp.latency_ms)
        naive_totals.append(resp.latency_ms)
        print(
            f"  [Naive turn {idx + 1}] in={resp.input_tokens} tok | "
            f"TTFT={resp.ttft_ms}ms | total={resp.latency_ms}ms | lint_errors={naive_frame.lint().has_errors}"
        )

    # 1B. ctxir: immutable system+runbook prefix, volatile timestamp in Ephemeral tail!
    ctxir_ttfts = []
    ctxir_totals = []
    ctx_base = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", LARGE_SYSTEM_SPEC)
        .with_memory_slice("rb", RUNBOOK_BODY, Provenance("kb://kv", version="v4", scope="infra"))
    )
    for idx, q in enumerate(questions):
        ts = f"2026-12-22T15:0{idx}:00Z"
        ctx_frame = ctx_base.with_turn(f"u{idx}", "user", q).upsert_ephemeral("clock", ts)
        compiled = ctx_frame.compile("vllm", CompileOptions(args.model, max_tokens=48))
        resp = execute_compiled_stream(compiled, endpoint, transport=transport)
        ctxir_ttfts.append(resp.ttft_ms or resp.latency_ms)
        ctxir_totals.append(resp.latency_ms)
        print(
            f"  [ctxir turn {idx + 1}] in={resp.input_tokens} tok | "
            f"TTFT={resp.ttft_ms}ms | total={resp.latency_ms}ms | lint_errors={ctx_frame.lint().has_errors}"
        )

    # Warm turns (turns 2 & 3) compare steady-state KV-cache reuse vs naive cache-busting
    naive_warm_ttft = sum(naive_ttfts[1:]) / len(naive_ttfts[1:])
    ctxir_warm_ttft = sum(ctxir_ttfts[1:]) / len(ctxir_ttfts[1:])
    ttft_cut = (
        ((naive_warm_ttft - ctxir_warm_ttft) / naive_warm_ttft) * 100.0
        if naive_warm_ttft > 0
        else 0.0
    )
    print(
        f"  --> Steady-state (turns 2-3) avg TTFT: Naive={naive_warm_ttft:.0f}ms vs "
        f"ctxir={ctxir_warm_ttft:.0f}ms (TTFT reduction: {ttft_cut:+.1f}%)\n"
    )

    print("=== Benchmark 2: Multi-Agent Parallel Fan-Out (`fan_out_subagents`) ===")
    parent = ctx_base
    for i in range(12):
        parent = parent.with_turn(
            f"hist-{i}",
            "user" if i % 2 == 0 else "assistant",
            f"Historical investigation turn {i}: cluster telemetry logs and pod status dump. " * 12,
        )

    router = EscalationRouter(
        [ModelCandidate(args.model, "vllm", "fast", PricingModel(0.05, 0.005, 0.05, 16))],
        EscalationPolicy(),
    )
    tracker = ExecutionTracker(ExecutionBudget(max_steps=10, max_cost_usd=0.50, max_subagent_forks=6))
    recorder = TraceRecorder()
    tasks = [
        SubAgentTask("gpu-agent", "One sentence: check GPU KV pressure.", max_tokens=48),
        SubAgentTask("net-agent", "One sentence: check Envoy 5xx rates.", max_tokens=48),
        SubAgentTask("k8s-agent", "One sentence: check OOMKilled pod restarts.", max_tokens=48),
    ]
    report = fan_out_subagents(
        parent,
        tasks,
        router,
        tracker,
        {"vllm": endpoint},
        transport=transport,
        max_workers=1 if args.live_ollama else 3,
        stream=True,
        trace_recorder=recorder,
    )
    print(
        f"  Workers completed : {report.completed_workers}/{len(tasks)} | "
        f"Tokens cut vs uncompacted parent: {report.total_parent_tokens_if_uncompacted:,} -> "
        f"{report.total_sliced_tokens:,} (-{report.token_reduction_pct:.1f}%)"
    )
    print(
        f"  Shared prefix hit : {report.avg_parent_prefix_hit_ratio * 100:.1f}% | "
        f"Wall time: {report.wall_time_ms}ms | Telemetry summary: {recorder.summary()}"
    )


if __name__ == "__main__":
    main()
