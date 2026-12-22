"""Phase 9 Cloud Verification Demo: `AgentToolLoop` + Cloud Prefix-Cache TTFT Benchmark.

Verifies `ctxir` against a frontier cloud model (`deepseek-v4.1-flash:1214-cloud`
via Ollama Cloud on `http://127.0.0.1:11434`):
  1. Multi-round structured tool-calling loop (`AgentToolLoop` + `ToolRegistry`)
     checking real tool execution, append-only `Role::Tool` caching, and OTLP export.
  2. Head-to-head Naive (timestamp-in-system-prompt) vs. `ctxir` (ephemeral tail)
     3-turn streaming TTFT & cached-token benchmark on ~3,000-token prompts.

Run offline (CI-safe mock):
    python examples/phase9_cloud_tool_loop_demo.py

Run live against cloud `deepseek-v4.1-flash:1214-cloud`:
    python examples/phase9_cloud_tool_loop_demo.py --live-cloud
"""

from __future__ import annotations

import argparse
import json

from ctxir import (
    AgentToolLoop,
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
    ToolRegistry,
    TraceRecorder,
    execute_compiled_stream,
)

CLOUD_SYSTEM_SPEC = (
    "You are an autonomous Kubernetes and GPU inference reliability architect. "
    "Always verify pod state and KV-cache metrics using tools when available, "
    "preserve strict read-before-write safety invariants, and keep final answers "
    "concise (1-2 sentences). "
) * 35  # ~1,750 tokens

CLOUD_RUNBOOK = (
    "Runbook Reference: Elevated TTFT paired with KV-cache utilization >95% and "
    "OOMKilled pods indicates prefix-cache thrashing or oversized max_model_len. "
    "Verify stable prefix hashing across replicas and move timestamps to ephemeral tail. "
) * 18


def main() -> None:
    parser = argparse.ArgumentParser(description="ctxir Phase 9 cloud verification demo")
    parser.add_argument("--live-cloud", action="store_true", help="Run live against cloud model via 127.0.0.1:11434")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="deepseek-v4.1-flash:1214-cloud")
    parser.add_argument("--otlp-out", default=None, help="Optional path to write OTLP/JSON spans")
    args = parser.parse_args()

    endpoint = ProviderEndpoint.ollama(base_url=args.ollama_url, timeout_secs=120.0)
    recorder = TraceRecorder()

    # 1. Multi-round tool-calling loop
    registry = ToolRegistry()
    registry.register(
        "kubectl_get_pods",
        "List pods and their status in a Kubernetes namespace",
        {
            "type": "object",
            "properties": {"namespace": {"type": "string"}},
            "required": ["namespace"],
        },
        lambda a: {
            "namespace": a.get("namespace", "inference"),
            "pods": [
                {"name": "vllm-worker-1", "status": "Running", "restarts": 0},
                {"name": "vllm-worker-3", "status": "OOMKilled", "restarts": 4},
            ],
        },
    )
    registry.register(
        "prom_kv_pressure",
        "Query current vLLM KV-cache utilization percentage for a worker pod",
        {
            "type": "object",
            "properties": {"pod": {"type": "string"}},
            "required": ["pod"],
        },
        lambda a: {"pod": a.get("pod", "vllm-worker-3"), "kv_cache_pct": 99.2, "hit_ratio": 0.14},
    )

    if args.live_cloud:
        loop_tx = None
        bench_tx = None
    else:
        step = {"n": 0}

        def mock_loop(_u, _h, payload):
            step["n"] += 1
            if step["n"] == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "kubectl_get_pods",
                                            "arguments": '{"namespace":"inference"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 240, "completion_tokens": 24},
                }
            return {
                "choices": [
                    {
                        "message": {
                            "content": "Pod vllm-worker-3 is OOMKilled (4 restarts); inspect KV cache limits."
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 310,
                    "completion_tokens": 18,
                    "prompt_tokens_details": {"cached_tokens": 235},
                },
            }

        loop_tx = MockHttpTransport(mock_loop)
        bench_tx = MockHttpTransport(
            lambda _u, _h, p: {
                "choices": [{"message": {"content": "High severity: check KV cache thrashing."}}],
                "usage": {
                    "prompt_tokens": sum(len(str(m.get("content", ""))) for m in p.get("messages", [])) // 4,
                    "completion_tokens": 12,
                },
            }
        )

    router = EscalationRouter(
        [
            ModelCandidate(
                args.model,
                "vllm",
                "balanced",
                PricingModel(0.20, 0.02, 0.20, 16),
                max_context_tokens=1_000_000,
                expected_latency_ms=2000,
                supports_tools=True,
            )
        ],
        EscalationPolicy(),
    )
    tracker = ExecutionTracker(ExecutionBudget(max_steps=8, max_tool_calls=6, max_cost_usd=0.25))
    loop = AgentToolLoop(
        registry,
        router,
        tracker,
        {"vllm": endpoint},
        transport=loop_tx,
        stream=True,
        trace_recorder=recorder,
    )

    print(
        f"=== Experiment 1: Cloud Tool-Calling Loop ({'LIVE' if args.live_cloud else 'Offline Mock'}, model={args.model}) ==="
    )
    base_frame = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix(
            "sys",
            "You are a concise Kubernetes SRE agent. Always call kubectl_get_pods before answering "
            "questions about pod status, then summarize the failing pod in one sentence.",
        )
        .with_memory_slice(
            "rb",
            "The inference workload runs in namespace `inference`.",
            Provenance("kb://clusters", version="v1", scope="infra"),
        )
    )
    loop_res = loop.run(
        base_frame,
        "Which pod is unhealthy in the inference namespace?",
        max_rounds=3,
        max_tokens=512,
        ephemeral_id="clock",
        ephemeral_text="2026-12-22T15:00:00Z",
    )
    print(
        f"  Rounds: {loop_res.rounds} | Tool calls: {loop_res.executed_tools} | "
        f"Halted: {loop_res.halted_by_budget}"
    )
    for idx, r in enumerate(loop_res.responses):
        print(
            f"  [Round {idx + 1}] ttft={r.ttft_ms}ms | total={r.latency_ms}ms | "
            f"in={r.input_tokens} (cached={r.cached_tokens}) | out={r.output_tokens} | "
            f"tools={[tc.name for tc in r.tool_calls]}"
        )
    print(f"  Final reply: {loop_res.final_text.strip()[:220]}\n")

    # 2. Head-to-head Cloud Prefix-Cache Streaming TTFT Benchmark (Naive vs ctxir)
    print(
        f"=== Experiment 2: Cloud Streaming TTFT Benchmark ({'LIVE' if args.live_cloud else 'Offline Mock'}, model={args.model}) ==="
    )
    questions = [
        "Worker-1 is at 98% KV pressure. Reply in one sentence.",
        "Worker-2 is at 97% KV pressure. Reply in one sentence.",
        "Worker-3 OOMKilled twice. Reply in one sentence.",
    ]

    naive_ttfts = []
    for idx, q in enumerate(questions):
        ts = f"2026-12-22T15:0{idx}:00Z"
        nf = (
            ContextFrame()
            .with_pinned_prefix("sys", f"Current UTC time: {ts}\n{CLOUD_SYSTEM_SPEC}")
            .with_memory_slice("rb", CLOUD_RUNBOOK)
            .with_turn(f"u{idx}", "user", q)
        )
        comp = nf.compile("vllm", CompileOptions(args.model, max_tokens=256))
        resp = execute_compiled_stream(comp, endpoint, transport=bench_tx)
        naive_ttfts.append(resp.ttft_ms or resp.latency_ms)
        print(
            f"  [Naive turn {idx + 1}] in={resp.input_tokens} (cached={resp.cached_tokens}) | "
            f"TTFT={resp.ttft_ms}ms | total={resp.latency_ms}ms | lint_errors={nf.lint().has_errors}"
        )

    ctxir_ttfts = []
    ctx_root = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", CLOUD_SYSTEM_SPEC)
        .with_memory_slice("rb", CLOUD_RUNBOOK, Provenance("kb://kv", version="v4", scope="infra"))
    )
    for idx, q in enumerate(questions):
        ts = f"2026-12-22T15:0{idx}:00Z"
        cf = ctx_root.with_turn(f"u{idx}", "user", q).upsert_ephemeral("clock", ts)
        comp = cf.compile("vllm", CompileOptions(args.model, max_tokens=256))
        resp = execute_compiled_stream(comp, endpoint, transport=bench_tx)
        ctxir_ttfts.append(resp.ttft_ms or resp.latency_ms)
        print(
            f"  [ctxir turn {idx + 1}] in={resp.input_tokens} (cached={resp.cached_tokens}) | "
            f"TTFT={resp.ttft_ms}ms | total={resp.latency_ms}ms | lint_errors={cf.lint().has_errors}"
        )

    n_warm = sum(naive_ttfts[1:]) / len(naive_ttfts[1:])
    c_warm = sum(ctxir_ttfts[1:]) / len(ctxir_ttfts[1:])
    cut_pct = ((n_warm - c_warm) / n_warm) * 100.0 if n_warm > 0 else 0.0
    print(
        f"  --> Cloud steady-state (turns 2-3) avg TTFT: Naive={n_warm:.0f}ms vs "
        f"ctxir={c_warm:.0f}ms (TTFT delta: {cut_pct:+.1f}%)"
    )

    if args.otlp_out:
        out = recorder.export_otlp_json(args.otlp_out)
        print(f"\nExported OTLP spans to {out} ({len(recorder.events)} span(s))")
    else:
        otlp = recorder.to_otlp_payload()
        span_cnt = len(otlp["resourceSpans"][0]["scopeSpans"][0]["spans"])
        print(f"\nOTLP telemetry ready: {span_cnt} span(s), summary={json.dumps(recorder.summary())}")


if __name__ == "__main__":
    main()
