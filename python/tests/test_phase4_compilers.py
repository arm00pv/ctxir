import json
import pytest

from ctxir import (
    CompileOptions,
    ContextFrame,
    McpImportOptions,
    Provenance,
    compile_frame,
    export_mcp_tools,
    parse_mcp_tools,
)


def _mcp_tools_rpc(reverse: bool = False):
    tools = [
        {
            "name": "prom_query",
            "description": "Execute a PromQL query\r\n" if not reverse else "Execute a PromQL query\n",
            "inputSchema": (
                {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}
                if not reverse
                else {"required": ["expr"], "properties": {"expr": {"type": "string"}}, "type": "object"}
            ),
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "kubectl_get",
            "description": "List Kubernetes objects",
            "inputSchema": {
                "type": "object",
                "properties": {"kind": {"type": "string"}, "namespace": {"type": "string"}},
                "required": ["kind"],
            },
        },
    ]
    if reverse:
        tools = list(reversed(tools))
    return {"jsonrpc": "2.0", "id": 7, "result": {"tools": tools}}


def test_mcp_import_canonicalizes_order_schema_keys_and_roundtrips():
    opts = McpImportOptions(server_prefix="k8s__")
    tools_a = parse_mcp_tools(_mcp_tools_rpc(reverse=False), opts)
    tools_b = parse_mcp_tools(json.dumps(_mcp_tools_rpc(reverse=True)), opts)

    assert [t.name for t in tools_a] == ["k8s__kubectl_get", "k8s__prom_query"]
    assert [t.name for t in tools_b] == ["k8s__kubectl_get", "k8s__prom_query"]

    frame_a = ContextFrame().with_pinned_prefix("sys", "SRE").with_mcp_tools("mcp", _mcp_tools_rpc(False), opts)
    frame_b = ContextFrame().with_pinned_prefix("sys", "SRE").with_mcp_tools("mcp", _mcp_tools_rpc(True), opts)
    assert frame_a.root_prefix_hash() == frame_b.root_prefix_hash()

    exported = export_mcp_tools(tools_a)
    assert [t["name"] for t in exported["tools"]] == ["k8s__kubectl_get", "k8s__prom_query"]
    assert "inputSchema" in exported["tools"][0]


def test_compile_all_four_providers_from_single_frame():
    frame = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", "You are an SRE fleet coordinator.")
        .with_mcp_tools("mcp", _mcp_tools_rpc(reverse=True))
        .with_memory_slice(
            "rb-kv",
            "Check vLLM prefix hit rate before scaling.",
            Provenance("kb://vllm", version="v4", scope="infra"),
        )
        .with_turn("u1", "user", "Why is prefill latency high?")
        .with_turn("a1", "assistant", "Querying Prometheus now.")
        .with_turn(
            "t1",
            "tool",
            '{"hit_ratio": 0.14}',
            tool_call_id="call_42",
            name="prom_query",
        )
        .with_ephemeral("meta", "timestamp=2026-12-22T15:00:00Z")
    )

    # 1. OpenAI
    oa = frame.compile("openai", CompileOptions("gpt-4o", max_tokens=512, temperature=0.1))
    assert oa.provider == "openai"
    assert oa.payload["model"] == "gpt-4o"
    assert oa.payload["prompt_cache_key"].startswith("ctxir:")
    assert [t["function"]["name"] for t in oa.payload["tools"]] == ["kubectl_get", "prom_query"]
    assert "[ephemeral id=meta]" in oa.payload["messages"][-1]["content"]

    # 2. Anthropic (with cache_control breakpoints + 1h TTL header + tool_result)
    ant = frame.compile(
        "anthropic",
        CompileOptions("claude-sonnet-4-20250514", max_tokens=2048, anthropic_cache_ttl="1h"),
    )
    assert ant.cache_breakpoints_placed == 2
    assert ant.headers["anthropic-version"] == "2023-06-01"
    assert ant.headers["anthropic-beta"] == "extended-cache-ttl-2025-04-11"
    assert ant.payload["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert ant.payload["tools"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    # Trailing user message merges tool_result + ephemeral text cleanly
    last_parts = ant.payload["messages"][-1]["content"]
    assert last_parts[0]["type"] == "tool_result"
    assert last_parts[0]["tool_use_id"] == "call_42"
    assert "[ephemeral id=meta]" in last_parts[1]["text"]

    # 3. Gemini (systemInstruction, functionDeclarations, model role, functionResponse)
    gem = compile_frame(frame, "gemini", CompileOptions("gemini-2.5-pro", max_tokens=1024))
    assert len(gem.payload["systemInstruction"]["parts"]) == 2
    assert [d["name"] for d in gem.payload["tools"][0]["functionDeclarations"]] == [
        "kubectl_get",
        "prom_query",
    ]
    assert gem.payload["contents"][1]["role"] == "model"
    assert gem.payload["contents"][2]["parts"][0]["functionResponse"]["name"] == "prom_query"
    assert gem.payload["generationConfig"]["maxOutputTokens"] == 1024

    # 4. vLLM / llm-d OpenAI-compatible with routing affinity headers
    vllm = frame.compile("vllm", "meta-llama/Llama-3.3-70B-Instruct")
    assert vllm.headers["x-ctxir-stable-prefix-hash"] == frame.stable_prefix_hash()
    assert vllm.headers["x-request-affinity-key"].startswith("ctxir:")
    assert "prompt_cache_key" not in vllm.payload


def test_ephemeral_update_preserves_compiled_prefix_determinism():
    f1 = (
        ContextFrame()
        .with_pinned_prefix("sys", "Immutable fleet prompt.")
        .with_mcp_tools("mcp", _mcp_tools_rpc(False))
        .with_turn("u1", "user", "Check pods")
        .with_ephemeral("clock", "2026-12-22T15:00:00Z")
    )
    f2 = f1.upsert_ephemeral("clock", "2026-12-22T15:05:00Z")

    c1 = f1.compile("anthropic", "claude-sonnet-4-20250514")
    c2 = f2.compile("anthropic", "claude-sonnet-4-20250514")
    assert c1.stable_prefix_hash == c2.stable_prefix_hash
    assert c1.payload["system"] == c2.payload["system"]
    assert c1.payload["tools"] == c2.payload["tools"]
    assert c1.payload_json() != c2.payload_json()


def test_phase4_validation_errors():
    with pytest.raises(ValueError, match="invalid provider"):
        ContextFrame().compile("unknown_provider", "model-x")

    with pytest.raises(ValueError, match="model must not be empty"):
        CompileOptions("   ")

    with pytest.raises(ValueError, match="expected MCP tools array"):
        parse_mcp_tools({"unexpected": 123})
