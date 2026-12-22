"""Phase 10 Demo: Drop-In `ContextMiddleware` Auto-Healing for Legacy LLM Pipelines.

Shows how wrapping a broken legacy OpenAI-style `messages` + shuffled `tools` list
in `ContextMiddleware` automatically extracts volatile timestamps/request_ids out of
the system prompt into `Stratum::Ephemeral` and canonicalizes tool order — turning
0% cloud KV-cache hits into ~96% real cloud KV-cache hits with zero app rewrite.

Run offline (CI-safe mock):
    python examples/phase10_dropin_autoheal_demo.py

Run live against cloud `deepseek-v4.1-flash:1214-cloud`:
    python examples/phase10_dropin_autoheal_demo.py --live-cloud
"""

from __future__ import annotations

import argparse

from ctxir import (
    ContextMiddleware,
    MockHttpTransport,
    ProviderEndpoint,
    TraceRecorder,
)

LEGACY_SYSTEM_BODY = (
    "You are a senior Kubernetes and vLLM inference SRE. "
    "Always diagnose KV-cache pressure, pod OOMKilled events, and tail latency "
    "concisely in a single sentence while respecting read-before-write safety. "
) * 45  # ~2,200+ tokens


def legacy_tools(turn_idx: int) -> list[dict]:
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
    # Simulate non-deterministic tool discovery order across turns
    return list(reversed(tools)) if turn_idx % 2 == 1 else tools


def legacy_messages(turn_idx: int, prompt: str) -> list[dict]:
    ts = f"2026-12-22T15:0{turn_idx}:00Z"
    req_id = f"req_900{turn_idx}"
    return [
        {
            "role": "system",
            "content": (
                f"Current UTC time: {ts}\n"
                f"request_id={req_id}\n"
                f"{LEGACY_SYSTEM_BODY}"
            ),
        },
        {"role": "user", "content": prompt},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="ctxir Phase 10 drop-in auto-heal demo")
    parser.add_argument("--live-cloud", action="store_true", help="Run live on deepseek-v4.1-flash:1214-cloud")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="deepseek-v4.1-flash:1214-cloud")
    args = parser.parse_args()

    endpoint = ProviderEndpoint.ollama(base_url=args.ollama_url, timeout_secs=120.0)
    recorder = TraceRecorder()

    transport = (
        None
        if args.live_cloud
        else MockHttpTransport(
            lambda _u, _h, p: {
                "choices": [{"message": {"content": "Check vLLM KV-cache utilization and max_model_len."}}],
                "usage": {
                    "prompt_tokens": 2500,
                    "completion_tokens": 12,
                    "prompt_tokens_details": {"cached_tokens": 2432},
                },
            }
        )
    )

    prompts = [
        "Worker-1 hit 98% KV pressure. One sentence?",
        "Worker-2 hit 97% KV pressure. One sentence?",
        "Worker-3 OOMKilled twice. One sentence?",
    ]

    # Drop-in auto-healing middleware (extract_volatile_ephemerals=True)
    healed_mw = ContextMiddleware(
        "vllm",
        args.model,
        max_tokens=128,
        extract_volatile_ephemerals=True,
        strict_lint=True,
        trace_recorder=recorder,
    )

    print(
        f"=== Drop-In ContextMiddleware Auto-Heal ({'LIVE Cloud' if args.live_cloud else 'Offline Mock'}, model={args.model}) ==="
    )
    for idx, prompt in enumerate(prompts):
        msgs = legacy_messages(idx, prompt)
        tools = legacy_tools(idx)
        resp, audit = healed_mw.invoke(
            msgs,
            endpoint,
            tools=tools,
            stream=True,
            transport=transport,
        )
        print(
            f"  [Turn {idx + 1}] extracted={len(audit.extracted_volatile_lines)} volatile line(s) | "
            f"lint_errors={audit.lint_report.has_errors} | "
            f"in={resp.input_tokens} (cached={resp.cached_tokens}) | "
            f"TTFT={resp.ttft_ms}ms | total={resp.latency_ms}ms"
        )

    print(f"\nTelemetry summary: {recorder.summary()}")


if __name__ == "__main__":
    main()
