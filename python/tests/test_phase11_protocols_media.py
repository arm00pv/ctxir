import pytest

from ctxir import (
    CompileOptions,
    ContextFrame,
    MockHttpTransport,
    ProviderEndpoint,
    build_wire_request,
    execute_compiled,
)


def test_universal_provider_endpoints_cover_all_major_protocols():
    frame = (
        ContextFrame()
        .with_pinned_prefix("sys", "Be concise.")
        .with_turn("u1", "user", "Hello")
    )

    # OpenAI Responses API (/v1/responses)
    resp_compiled = frame.compile("openai_responses", CompileOptions("gpt-4o", max_tokens=128))
    ep_resp = ProviderEndpoint.openai_responses(api_key="sk-oa")
    url, headers, _ = build_wire_request(resp_compiled, ep_resp)
    assert url == "https://api.openai.com/v1/responses"
    assert headers["authorization"] == "Bearer sk-oa"
    assert resp_compiled.payload["max_output_tokens"] == 128

    tx_resp = MockHttpTransport(
        lambda _u, _h, _p: {
            "output_text": "hello responses",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "fc_1",
                    "name": "ping",
                    "arguments": '{"host":"node-1"}',
                }
            ],
            "usage": {
                "input_tokens": 150,
                "output_tokens": 9,
                "input_tokens_details": {"cached_tokens": 128},
            },
        }
    )
    parsed = execute_compiled(resp_compiled, ep_resp, transport=tx_resp)
    assert parsed.text == "hello responses"
    assert parsed.cached_tokens == 128
    assert parsed.tool_calls[0].name == "ping"

    # DeepSeek direct API
    ds_compiled = frame.compile("vllm", "deepseek-chat")
    url, headers, _ = build_wire_request(ds_compiled, ProviderEndpoint.deepseek(api_key="ds-k"))
    assert url == "https://api.deepseek.com/v1/chat/completions"
    assert headers["authorization"] == "Bearer ds-k"

    # OpenRouter (supports Claude, OpenAI, DeepSeek, Gemini, Llama via unified gateway)
    or_compiled = frame.compile("vllm", "anthropic/claude-sonnet-4")
    or_ep = ProviderEndpoint.openrouter(
        api_key="or-k", app_url="https://ctxir.dev", app_name="ctxir"
    )
    url, headers, _ = build_wire_request(or_compiled, or_ep)
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert headers["authorization"] == "Bearer or-k"
    assert headers["http-referer"] == "https://ctxir.dev"
    assert headers["x-title"] == "ctxir"

    # Groq, Together, xAI, Azure OpenAI, custom OpenAI-compatible gateway
    url, _, _ = build_wire_request(ds_compiled, ProviderEndpoint.groq(api_key="g-k"))
    assert url == "https://api.groq.com/openai/v1/chat/completions"

    url, _, _ = build_wire_request(ds_compiled, ProviderEndpoint.together(api_key="t-k"))
    assert url == "https://api.together.xyz/v1/chat/completions"

    url, _, _ = build_wire_request(ds_compiled, ProviderEndpoint.xai(api_key="x-k"))
    assert url == "https://api.x.ai/v1/chat/completions"

    oa_compiled = frame.compile("openai", "gpt-4o")
    az_ep = ProviderEndpoint.azure_openai(
        "https://my-res.openai.azure.com", "gpt4o-prod", api_key="az-secret"
    )
    url, headers, _ = build_wire_request(oa_compiled, az_ep)
    assert (
        url
        == "https://my-res.openai.azure.com/openai/deployments/gpt4o-prod/chat/completions?api-version=2024-10-21"
    )
    assert headers["api-key"] == "az-secret"
    assert "authorization" not in headers

    custom_ep = ProviderEndpoint.openai_compatible(
        "http://127.0.0.1:4000", api_key="lite-k", chat_path="/chat/completions"
    )
    url, headers, _ = build_wire_request(ds_compiled, custom_ep)
    assert url == "http://127.0.0.1:4000/chat/completions"
    assert headers["authorization"] == "Bearer lite-k"


def test_multimodal_media_blocks_hash_deterministically_and_compile_across_providers():
    frame_win = (
        ContextFrame()
        .with_pinned_prefix("sys", "Vision SRE\r\nRules")
        .with_media(
            "topology-img",
            "image",
            "image/png",
            "https://example.com/topology.png",
            stratum="memory_slice",
            caption="Cluster diagram\r\n",
            estimated_tokens=512,
        )
        .with_turn("u1", "user", "Find the bottleneck.\r\n")
    )
    frame_unix = (
        ContextFrame()
        .with_pinned_prefix("sys", "Vision SRE\nRules")
        .with_media(
            "topology-img",
            "image",
            "image/png",
            "https://example.com/topology.png",
            stratum="memory_slice",
            caption="Cluster diagram\n",
            estimated_tokens=512,
        )
        .with_turn("u1", "user", "Find the bottleneck.\n")
    )

    # Cross-OS determinism: Windows CRLF and Unix LF produce bit-identical hashes & wire payloads
    assert frame_win.root_prefix_hash() == frame_unix.root_prefix_hash()
    assert frame_win.compile("openai", "gpt-4o").payload_json() == frame_unix.compile(
        "openai", "gpt-4o"
    ).payload_json()

    oa = frame_unix.compile("openai", "gpt-4o")
    assert any(
        isinstance(m.get("content"), list)
        and any(p.get("type") == "image_url" for p in m["content"])
        for m in oa.payload["messages"]
    )

    ant = frame_unix.compile("anthropic", "claude-sonnet-4-20250514")
    assert ant.cache_breakpoints_placed == 2
    assert any(
        p.get("type") == "image" and p.get("source", {}).get("type") == "url"
        for m in ant.payload["messages"]
        for p in m["content"]
    )

    gem = frame_unix.compile("gemini", "gemini-2.5-pro")
    assert any(
        "fileData" in p for c in gem.payload["contents"] for p in c["parts"]
    )

    with pytest.raises(ValueError, match="invalid media_kind"):
        ContextFrame().with_media("bad", "video", "video/mp4", "https://x/a.mp4")
