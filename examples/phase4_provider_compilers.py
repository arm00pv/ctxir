"""Phase 4 Demo: MCP Tool Ingestion & Multi-Provider Prefix-Cache-Safe Compilation.

Demonstrates ingesting a raw MCP `tools/list` JSON-RPC response (with shuffled
tools and unordered schema keys) into a single `ContextFrame` and compiling it
into wire-ready payloads & KV-cache routing headers for OpenAI, Anthropic,
Gemini, and vLLM / llm-d.

Run:
    python examples/phase4_provider_compilers.py
"""

from ctxir import CompileOptions, ContextFrame, McpImportOptions, Provenance


def main() -> None:
    mcp_tools_list_rpc = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "tools": [
                {
                    "name": "prom_query",
                    "description": "Execute an instant PromQL query",
                    "inputSchema": {
                        "required": ["expr"],
                        "properties": {"expr": {"type": "string"}},
                        "type": "object",
                    },
                    "annotations": {"readOnlyHint": True},
                },
                {
                    "name": "kubectl_get",
                    "description": "List Kubernetes resources in a namespace",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "namespace": {"type": "string"},
                            "kind": {"type": "string"},
                        },
                        "required": ["kind"],
                    },
                },
            ]
        },
    }

    frame = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix("fleet-sys", "You are an autonomous SRE reliability agent.")
        .with_mcp_tools("k8s-mcp", mcp_tools_list_rpc, McpImportOptions(server_prefix="k8s__"))
        .with_memory_slice(
            "rb-kv",
            "Verify vLLM prefix-cache hit rates before scaling inference replicas.",
            Provenance("kb://vllm-runbook", version="v4", scope="infra"),
        )
        .with_turn("u1", "user", "Why is p99 TTFT elevated on pool-a?")
        .with_ephemeral("req-meta", "timestamp=2026-12-22T15:00:00Z request_id=req_7812")
    )

    targets = [
        ("openai", CompileOptions("gpt-4o", max_tokens=512)),
        (
            "anthropic",
            CompileOptions(
                "claude-sonnet-4-20250514",
                max_tokens=2048,
                anthropic_cache_ttl="1h",
            ),
        ),
        ("gemini", CompileOptions("gemini-2.5-pro", max_tokens=1024, temperature=0.2)),
        ("vllm", CompileOptions("meta-llama/Llama-3.3-70B-Instruct", max_tokens=512)),
    ]

    print(f"Stable prefix hash: {frame.stable_prefix_hash()}\n")
    for provider, opts in targets:
        req = frame.compile(provider, opts)
        print(f"=== {req.provider.upper()} ({req.model}) ===")
        print(f"  Payload bytes     : {len(req.payload_json()):,}")
        print(f"  Cache breakpoints : {req.cache_breakpoints_placed}")
        print(f"  Routing headers   : {req.headers}")
        if provider == "openai":
            print(f"  prompt_cache_key  : {req.payload.get('prompt_cache_key')}")
        elif provider == "anthropic":
            print(f"  system blocks     : {len(req.payload.get('system', []))}")
            print(f"  last tool cache   : {req.payload['tools'][-1].get('cache_control')}")
        elif provider == "gemini":
            decls = req.payload["tools"][0]["functionDeclarations"]
            print(f"  functionDecls     : {[d['name'] for d in decls]}")
        elif provider == "vllm":
            print(f"  affinity header   : {req.headers.get('x-request-affinity-key')}")
        print()


if __name__ == "__main__":
    main()
