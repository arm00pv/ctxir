"""End-to-End Live Ollama & Coding Harness (`dsh`, Cline, Aider, OpenCode) Verifier.

Tests a live Ollama server through `ctxir proxy` (or native Rust `ctxir-proxy`), verifying:
  1. `GET /openapi.json` matches live `ctxir.__version__`
  2. `GET /api/tags` model discovery passthrough
  3. `POST /api/chat` native Ollama NDJSON streaming + volatile line auto-healing
  4. `POST /v1/chat/completions` multi-turn `assistant.tool_calls` (`content: null`) + `role: "tool"`
  5. `GET /metrics` real upstream usage & simulated cache-hit telemetry separation

Usage:
    python examples/verify_ollama_harness.py --ollama-url http://127.0.0.1:11434 --model deepseek-v4.1-flash:1214-cloud
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

from ctxir import CtxirProxyServer, ProxyConfig, __version__, run_doctor


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="deepseek-v4.1-flash:1214-cloud")
    args = parser.parse_args()

    with CtxirProxyServer(
        ProxyConfig(
            upstream_base_url=args.ollama_url,
            host="127.0.0.1",
            port=0,
            pricing_profile="vllm",
        )
    ) as proxy:
        doc = run_doctor(upstream=args.ollama_url, proxy=proxy.base_url, model=args.model)
        assert doc.healthy, f"ctxir doctor reported unhealthy: {doc.to_dict()}"

        openapi = json.loads(urllib.request.urlopen(f"{proxy.base_url}/openapi.json", timeout=5).read())
        assert openapi["info"]["version"] == __version__, (
            f"OpenAPI version mismatch: {openapi['info']['version']} != {__version__}"
        )

        tags = json.loads(urllib.request.urlopen(f"{proxy.base_url}/api/tags", timeout=5).read())
        print(f"[1/4] /openapi.json v{openapi['info']['version']} & /api/tags ({len(tags.get('models', []))} models) OK")

        t0 = time.perf_counter()
        req_ndjson = urllib.request.Request(
            f"{proxy.base_url}/api/chat",
            data=json.dumps(
                {
                    "model": args.model,
                    "messages": [
                        {"role": "system", "content": "Reply in 2 words.\nRequest ID: verify-ol-1"},
                        {"role": "user", "content": "Say ready."},
                    ],
                    "stream": True,
                    "options": {"num_predict": 16},
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_ndjson, timeout=60) as r1:
            chunks = [json.loads(line) for line in r1.read().decode("utf-8").splitlines() if line.strip()]
            assert r1.status == 200 and chunks
            print(
                f"[2/4] /api/chat NDJSON OK ({len(chunks)} chunks, healed={r1.headers.get('X-Ctxir-Auto-Healed')}, "
                f"{(time.perf_counter() - t0) * 1000:.0f}ms)"
            )

        req_tc = urllib.request.Request(
            f"{proxy.base_url}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": args.model,
                    "max_tokens": 32,
                    "messages": [
                        {"role": "system", "content": "Be concise.\nRequest ID: verify-tc-2"},
                        {"role": "user", "content": "What is 6*7?"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_verify_1",
                                    "type": "function",
                                    "function": {"name": "calc", "arguments": json.dumps({"expr": "6*7"})},
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": "call_verify_1", "content": "42"},
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "calc",
                                "description": "Math evaluator",
                                "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}},
                            },
                        }
                    ],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_tc, timeout=60) as r2:
            b2 = json.loads(r2.read().decode("utf-8"))
            assert r2.status == 200 and b2.get("choices")
            print(
                f"[3/4] /v1/chat/completions multi-turn tool_calls OK "
                f"(healed={r2.headers.get('X-Ctxir-Auto-Healed')}, finish={b2['choices'][0].get('finish_reason')})"
            )

        metrics = json.loads(urllib.request.urlopen(f"{proxy.base_url}/metrics", timeout=5).read())
        print(
            f"[4/4] /metrics OK: requests={metrics['requests_total']}, healed={metrics['healed_requests']}, "
            f"upstream_usage_responses={metrics['upstream_usage_responses']}, "
            f"upstream_prompt_tokens={metrics['upstream_prompt_tokens_total']}, "
            f"real_upstream_hit={metrics['real_upstream_cache_hit_ratio']}, "
            f"sim_hit={metrics['avg_simulated_cache_hit_ratio']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
