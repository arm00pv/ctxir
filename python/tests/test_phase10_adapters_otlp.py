import pytest

from ctxir import (
    BudgetPolicy,
    CompactionStrategy,
    ContextMiddleware,
    MockHttpTransport,
    ProviderEndpoint,
    TraceRecorder,
    messages_to_frame,
)


def _legacy_tools(reverse: bool = False):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "prom_query",
                "description": "Run PromQL query",
                "parameters": {"properties": {"expr": {"type": "string"}}, "type": "object"},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "kubectl_get",
                "description": "List k8s objects",
                "parameters": {"type": "object", "properties": {"kind": {"type": "string"}}},
            },
        },
    ]
    return list(reversed(tools)) if reverse else tools


def test_messages_to_frame_auto_heals_volatile_system_lines_and_shuffled_tools():
    msgs_t1 = [
        {
            "role": "system",
            "content": (
                "Current time: 2026-12-22T15:00:00Z\n"
                "request_id=req_1001\n"
                "You are an enterprise SRE assistant.\n"
                "Follow read-before-write invariants."
            ),
        },
        {"role": "user", "content": "Check GPU pods."},
    ]
    msgs_t2 = [
        {
            "role": "system",
            "content": (
                "Current time: 2026-12-22T15:01:30Z\n"
                "request_id=req_1002\n"
                "You are an enterprise SRE assistant.\n"
                "Follow read-before-write invariants."
            ),
        },
        {"role": "user", "content": "Check GPU pods."},
    ]

    f1, vol1 = messages_to_frame(msgs_t1, tools=_legacy_tools(False))
    f2, vol2 = messages_to_frame(msgs_t2, tools=_legacy_tools(True))

    assert len(vol1) == 2
    assert len(vol2) == 2
    assert not f1.lint().has_errors
    assert not f2.lint().has_errors
    # Auto-healing guarantees identical stable prefix hash across both turns despite changing timestamps & shuffled tools!
    assert f1.stable_prefix_hash() == f2.stable_prefix_hash()
    assert f1.ordered_strata()[-1] == "ephemeral"


def test_context_middleware_invoke_wrap_callable_and_push_otlp():
    recorder = TraceRecorder()
    mw = ContextMiddleware(
        "vllm",
        "deepseek-v4.1-flash:1214-cloud",
        max_tokens=128,
        strict_lint=True,
        budget_policy=BudgetPolicy(max_tokens=800, min_recent_turns=1),
        compaction_strategy=CompactionStrategy.drop_oldest_turns(keep_recent=1),
        trace_recorder=recorder,
    )

    tx = MockHttpTransport(
        lambda _u, _h, p: {
            "choices": [{"message": {"content": f"ok:{p['model']}"}}],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 180},
            },
        }
    )

    long_sys = "Immutable fleet specification. " * 30
    msgs_a = [
        {"role": "system", "content": f"timestamp=2026-12-22T15:00:00Z\n{long_sys}"},
        {"role": "user", "content": "Turn 1"},
    ]
    msgs_b = [
        {"role": "system", "content": f"timestamp=2026-12-22T15:02:00Z\n{long_sys}"},
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Done 1"},
        {"role": "user", "content": "Turn 2"},
    ]

    resp_a, audit_a = mw.invoke(
        msgs_a, ProviderEndpoint.ollama(), tools=_legacy_tools(False), transport=tx
    )
    resp_b, audit_b = mw.invoke(
        msgs_b, ProviderEndpoint.ollama(), tools=_legacy_tools(True), stream=True, transport=tx
    )

    assert resp_a.text == "ok:deepseek-v4.1-flash:1214-cloud"
    assert resp_b.cached_tokens == 180
    assert audit_a.extracted_volatile_lines == ["timestamp=2026-12-22T15:00:00Z"]
    assert audit_b.simulated_cache_hit_ratio > 0.70

    # wrap_callable adapts arbitrary SDK functions cleanly
    seen_payloads = []
    wrapped = mw.wrap_callable(lambda payload: (seen_payloads.append(payload) or "sdk_ok"))
    sdk_res, sdk_audit = wrapped(msgs_a, tools=_legacy_tools(True))
    assert sdk_res == "sdk_ok"
    assert sdk_audit.compiled.payload["tools"][0]["function"]["name"] == "kubectl_get"

    # push_otlp posts standard OTLP/JSON resourceSpans over HTTP transport
    otlp_tx = MockHttpTransport(lambda _u, _h, p: {"acceptedSpans": len(p["resourceSpans"][0]["scopeSpans"][0]["spans"])})
    status, ack = recorder.push_otlp(
        "http://127.0.0.1:4318/v1/traces",
        service_name="ctxir-mw",
        headers={"authorization": "Bearer otel-tok"},
        transport=otlp_tx,
    )
    assert status == 200
    assert ack["acceptedSpans"] == 2
    assert otlp_tx.calls[0]["headers"]["authorization"] == "Bearer otel-tok"


def test_context_middleware_strict_lint_rejects_when_auto_heal_disabled():
    mw = ContextMiddleware(
        "openai",
        "gpt-4o",
        extract_volatile_ephemerals=False,
        strict_lint=True,
    )
    with pytest.raises(ValueError, match="strict_lint blocked middleware dispatch"):
        mw.prepare([{"role": "system", "content": "now=2026-12-22T15:00:00Z broken"}])
