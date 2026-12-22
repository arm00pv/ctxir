"""Phase 11 Demo: Universal Protocol Matrix & Multimodal ContextFrame Compilation.

Shows a single OS-agnostic `ContextFrame` (including a content-hashed image block
and canonical tools) compiling cleanly to every major LLM protocol and gateway:
OpenAI Chat, OpenAI Responses, Anthropic Claude, Google Gemini, DeepSeek,
OpenRouter, Azure OpenAI, Groq, Together, xAI, and local/cloud Ollama/vLLM.

Run offline:
    python examples/phase11_universal_protocols_demo.py

Run with live cloud verification on `deepseek-v4.1-flash:1214-cloud`:
    python examples/phase11_universal_protocols_demo.py --live-cloud
"""

from __future__ import annotations

import argparse

from ctxir import (
    CompileOptions,
    ContextFrame,
    ProviderEndpoint,
    ToolDef,
    build_wire_request,
    execute_compiled_stream,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="ctxir Phase 11 universal protocol matrix demo")
    parser.add_argument("--live-cloud", action="store_true", help="Verify live on deepseek-v4.1-flash:1214-cloud")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="deepseek-v4.1-flash:1214-cloud")
    args = parser.parse_args()

    frame = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("sys", "You are a cross-cloud infrastructure assistant. Be concise.")
        .with_tool_set(
            "tools",
            [ToolDef("kubectl_get", "List Kubernetes resources", {"type": "object"})],
        )
        .with_media(
            "topology-png",
            "image",
            "image/png",
            "https://example.com/cluster-topology.png",
            stratum="memory_slice",
            caption="Production vLLM cluster diagram",
        )
        .with_turn("u1", "user", "Summarize the single most likely prefill bottleneck.")
        .upsert_ephemeral("clock", "2026-12-22T15:00:00Z")
    )

    matrix = [
        ("OpenAI Chat", "openai", "gpt-4o", ProviderEndpoint.openai(api_key="demo")),
        ("OpenAI Responses", "openai_responses", "gpt-4o", ProviderEndpoint.openai_responses(api_key="demo")),
        ("Anthropic Claude", "anthropic", "claude-sonnet-4-20250514", ProviderEndpoint.anthropic(api_key="demo")),
        ("Google Gemini", "gemini", "gemini-2.5-pro", ProviderEndpoint.gemini(api_key="demo")),
        ("DeepSeek API", "vllm", "deepseek-chat", ProviderEndpoint.deepseek(api_key="demo")),
        (
            "OpenRouter",
            "vllm",
            "anthropic/claude-sonnet-4",
            ProviderEndpoint.openrouter(api_key="demo", app_name="ctxir"),
        ),
        (
            "Azure OpenAI",
            "openai",
            "gpt-4o",
            ProviderEndpoint.azure_openai("https://demo.openai.azure.com", "gpt4o", api_key="demo"),
        ),
        ("Groq", "vllm", "llama-3.3-70b-versatile", ProviderEndpoint.groq(api_key="demo")),
        ("xAI Grok", "vllm", "grok-3", ProviderEndpoint.xai(api_key="demo")),
        ("Ollama / vLLM", "vllm", args.model, ProviderEndpoint.ollama(base_url=args.ollama_url)),
    ]

    print(f"Single ContextFrame stable prefix hash: {frame.stable_prefix_hash()[:16]}...\n")
    print(f"{'Target':<18} {'Wire Protocol':<18} {'Bytes':>6}  {'Endpoint URL'}")
    print("-" * 92)
    for label, provider, model, ep in matrix:
        compiled = frame.compile(provider, CompileOptions(model, max_tokens=128))
        url, _headers, body = build_wire_request(compiled, ep)
        clean_url = url.split("?key=")[0]
        print(f"{label:<18} {provider:<18} {len(body):>6}  {clean_url}")

    if args.live_cloud:
        text_frame = (
            ContextFrame()
            .with_pinned_prefix("sys", "Reply in one concise sentence.")
            .with_turn("u1", "user", "Why does prefix stability cut LLM TTFT?")
        )
        ep = ProviderEndpoint.openai_compatible(args.ollama_url)
        compiled = text_frame.compile("vllm", CompileOptions(args.model, max_tokens=64))
        resp = execute_compiled_stream(compiled, ep)
        print(
            f"\nLive cloud check ({args.model}): ttft={resp.ttft_ms}ms, total={resp.latency_ms}ms, "
            f"reply={resp.text.strip()[:160]}"
        )


if __name__ == "__main__":
    main()
