import asyncio
import json
import time

from ctxir import (
    AdaptiveSession,
    AsyncAdaptiveSession,
    AsyncStdlibHttpTransport,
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
    async_execute_compiled,
    async_fan_out_subagents,
    execute_compiled_stream,
    fan_out_subagents,
)


def _router():
    return EscalationRouter(
        [
            ModelCandidate("lfm3-omni:latest", "vllm", "fast", PricingModel(0.05, 0.005, 0.05, 16)),
            ModelCandidate("lfm3-omni:32k", "vllm", "balanced", PricingModel(0.15, 0.015, 0.15, 16)),
        ],
        EscalationPolicy(),
    )


def test_stream_and_async_adaptive_session_with_jsonl_telemetry(tmp_path):
    trace_file = tmp_path / "session_trace.jsonl"
    recorder = TraceRecorder(trace_file)

    tx = MockHttpTransport(
        lambda _u, _h, payload: {
            "choices": [{"message": {"content": f"reply:{payload['model']}"}}],
            "usage": {"prompt_tokens": 180, "completion_tokens": 12},
        }
    )

    frame = ContextFrame().with_pinned_prefix("sys", "S" * 1600)
    compiled = frame.with_turn("u0", "user", "ping").compile("vllm", "lfm3-omni:latest")

    deltas = []
    stream_resp = execute_compiled_stream(
        compiled, ProviderEndpoint.ollama(), on_delta=deltas.append, transport=tx
    )
    assert stream_resp.text == "reply:lfm3-omni:latest"
    assert stream_resp.ttft_ms is not None
    assert deltas == ["reply:lfm3-omni:latest"]

    # Async single call
    async_resp = asyncio.run(
        async_execute_compiled(
            compiled, ProviderEndpoint.ollama(), transport=AsyncStdlibHttpTransport(tx)
        )
    )
    assert async_resp.text == "reply:lfm3-omni:latest"

    # AsyncAdaptiveSession with streaming + JSONL trace recorder
    sync_session = AdaptiveSession(
        frame,
        _router(),
        ExecutionTracker(ExecutionBudget(max_steps=6, max_cost_usd=0.25)),
        {"vllm": ProviderEndpoint.ollama()},
        transport=tx,
        stream=True,
        trace_recorder=recorder,
    )
    async_session = AsyncAdaptiveSession(sync_session)

    async def run_two():
        r1 = await async_session.step("u1", "First turn", complexity_score=0.20)
        r2 = await async_session.step("u2", "Second turn", complexity_score=0.50)
        return r1, r2

    r1, r2 = asyncio.run(run_two())
    assert r1.decision.action == "use_initial_tier"
    assert r2.decision.action == "hold_warm_cache"

    summary = recorder.summary()
    assert summary["event_count"] == 2
    assert summary["avg_ttft_ms"] is not None

    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    parsed = json.loads(lines[1])
    assert parsed["event"] == "session_step"
    assert parsed["action"] == "hold_warm_cache"


def test_fan_out_subagents_cuts_tokens_preserves_prefix_and_records_telemetry():
    parent = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", "Shared enterprise fleet instructions. " * 120)
        .with_memory_slice(
            "rb-kv",
            "KV-cache troubleshooting guide. " * 40,
            Provenance("kb://kv", version="v2", scope="infra"),
        )
    )
    for i in range(16):
        parent = parent.with_turn(f"t{i}", "user", f"Parent turn {i}: " + ("X" * 450))

    def slow_mock(_url, _headers, payload):
        time.sleep(0.02)
        return {
            "choices": [{"message": {"content": f"done:{payload['model']}"}}],
            "usage": {"prompt_tokens": 350, "completion_tokens": 20},
        }

    tx = MockHttpTransport(slow_mock)
    recorder = TraceRecorder()
    tracker = ExecutionTracker(ExecutionBudget(max_steps=10, max_cost_usd=0.50, max_subagent_forks=6))

    tasks = [
        SubAgentTask("gpu-agent", "Inspect GPU KV pressure.", ephemeral_text="worker=gpu"),
        SubAgentTask("net-agent", "Inspect Envoy 5xx rates.", ephemeral_text="worker=net"),
        SubAgentTask("k8s-agent", "Inspect pod evictions.", ephemeral_text="worker=k8s"),
    ]

    report = fan_out_subagents(
        parent,
        tasks,
        _router(),
        tracker,
        {"vllm": ProviderEndpoint.ollama()},
        transport=tx,
        max_workers=3,
        stream=True,
        trace_recorder=recorder,
    )

    assert report.completed_workers == 3
    assert report.halted_workers == 0
    assert report.token_reduction_pct > 50.0
    assert report.avg_parent_prefix_hit_ratio > 0.65
    assert tracker.state().subagent_forks == 3
    assert len(recorder.events) == 3

    # Async wrapper works identically
    async_tracker = ExecutionTracker(ExecutionBudget(max_steps=10, max_cost_usd=0.50))
    async_rep = asyncio.run(
        async_fan_out_subagents(
            parent,
            tasks[:2],
            _router(),
            async_tracker,
            {"vllm": ProviderEndpoint.ollama()},
            transport=tx,
            max_workers=2,
        )
    )
    assert async_rep.completed_workers == 2
