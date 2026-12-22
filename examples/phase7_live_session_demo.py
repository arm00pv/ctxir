"""Phase 7 End-to-End Demo: Full-Stack `AdaptiveSession` across Phases 1-7.

Exercises every phase in a single stateful agent session:
  - Phase 1: `ContextFrame` canonical strata + ephemeral tail updates
  - Phase 2: Static `lint()` gate + per-tier `PrefixCacheSimulator`
  - Phase 3: `BudgetPolicy` + `CompactionStrategy` auto-compaction
  - Phase 4: MCP `tools/list` ingestion + provider wire compilation
  - Phase 5: `ExecutionBudget` / `ExecutionTracker` + `EscalationRouter`
  - Phase 6: Calibrated token counting (`count_tokens("openai_cl100k")`)
  - Phase 7: Live HTTP execution via `AdaptiveSession` + `ProviderEndpoint.ollama()`

Run offline (CI-safe mock transport):
    python examples/phase7_live_session_demo.py

Run live against native Windows Ollama (`http://127.0.0.1:11434` with `lfm3-omni`):
    python examples/phase7_live_session_demo.py --live-ollama
"""

from __future__ import annotations

import argparse
import json

from ctxir import (
    AdaptiveSession,
    BudgetPolicy,
    CompactionStrategy,
    ContextFrame,
    EscalationPolicy,
    EscalationRouter,
    ExecutionBudget,
    ExecutionTracker,
    McpImportOptions,
    MockHttpTransport,
    ModelCandidate,
    PricingModel,
    Provenance,
    ProviderEndpoint,
)


def parse_json_object(text: str) -> bool:
    """Strict JSON verifier (strips optional markdown code fences)."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    try:
        obj = json.loads(cleaned)
        return isinstance(obj, dict) and "severity" in obj and "action" in obj
    except json.JSONDecodeError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="ctxir Phase 7 AdaptiveSession demo")
    parser.add_argument("--live-ollama", action="store_true", help="Call live Ollama on 127.0.0.1:11434")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--fast-model", default="lfm3-omni:latest")
    parser.add_argument("--balanced-model", default="lfm3-omni:32k")
    parser.add_argument("--force-first-retry", action="store_true", help="Reject step 1 fast reply once to demonstrate live escalation")
    args = parser.parse_args()

    mcp_tools = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "tools": [
                {
                    "name": "prom_query",
                    "description": "Run PromQL query",
                    "inputSchema": {"type": "object", "properties": {"expr": {"type": "string"}}},
                },
                {
                    "name": "kubectl_get",
                    "description": "List k8s resources",
                    "inputSchema": {"type": "object", "properties": {"kind": {"type": "string"}}},
                },
            ]
        },
    }

    frame = (
        ContextFrame(memory_ordering="sort_by_id")
        .with_pinned_prefix(
            "fleet-sys",
            "You are a concise Kubernetes SRE classifier. Respond ONLY with a compact JSON object "
            'having keys "severity" ("low"|"high"), "component", and "action". No markdown fences.',
        )
        .with_mcp_tools("k8s-mcp", mcp_tools, McpImportOptions(server_prefix="k8s__"))
        .with_memory_slice(
            "rb-kv",
            "If vLLM KV-cache utilization exceeds 95% with OOMKilled pods, severity is high.",
            Provenance("kb://vllm", version="v4", scope="infra"),
        )
    )

    router = EscalationRouter(
        [
            ModelCandidate(args.fast_model, "vllm", "fast", PricingModel(0.05, 0.005, 0.05, 16)),
            ModelCandidate(args.balanced_model, "vllm", "balanced", PricingModel(0.15, 0.015, 0.15, 16)),
        ],
        EscalationPolicy(),
    )
    tracker = ExecutionTracker(
        ExecutionBudget(
            max_steps=8,
            max_tokens=50_000,
            max_cost_usd=0.10,
            max_wall_time_ms=300_000,
            max_consecutive_errors=3,
        )
    )

    if args.live_ollama:
        transport = None
    else:
        call_count = {"n": 0}

        def mock_responder(_url, _headers, payload):
            call_count["n"] += 1
            if call_count["n"] == 2 and payload["model"] == args.fast_model:
                # Trigger an escalation retry on step 2 to demonstrate the full loop
                content = "unparseable draft"
            else:
                content = json.dumps(
                    {
                        "severity": "high",
                        "component": "vllm-worker-3",
                        "action": "Inspect KV-cache eviction pressure and adjust max_model_len.",
                    }
                )
            return {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 140, "completion_tokens": 36},
            }

        transport = MockHttpTransport(mock_responder)

    session = AdaptiveSession(
        frame,
        router,
        tracker,
        {"vllm": ProviderEndpoint.ollama(base_url=args.ollama_url)},
        transport=transport,
        budget_policy=BudgetPolicy(max_tokens=4_000, min_recent_turns=2),
        compaction_strategy=CompactionStrategy.checkpoint_batch(batch_size=2, keep_recent=2),
        strict_lint=True,
    )

    print(f"Initial calibrated token count: {session.frame.count_tokens('openai_cl100k')}\n")

    # Step 1: Initial triage on fast tier
    r1 = session.step(
        "u1",
        "Pod vllm-worker-3 OOMKilled twice with KV cache at 99%.",
        complexity_score=0.20,
        ephemeral_id="clock",
        ephemeral_text="2026-12-22T15:00:00Z",
        max_tokens=96,
        verifier=parse_json_object,
    )
    print("=== Step 1 ===")
    for line in r1.trace:
        print(" ", line)
    if r1.response:
        print("  Reply:", r1.response.text.strip()[:180])

    # Step 2: Follow-up near boundary (warm KV cache hold, or forced escalation if requested)
    forced_once = {"done": False}

    def step2_verifier(text: str) -> bool:
        if args.force_first_retry and not forced_once["done"]:
            forced_once["done"] = True
            return False
        return parse_json_object(text)

    r2 = session.step(
        "u2",
        "Follow-up: pod vllm-worker-4 now shows 97% KV cache pressure too. Classify.",
        complexity_score=0.50,
        ephemeral_id="clock",
        ephemeral_text="2026-12-22T15:00:30Z",
        max_tokens=96,
        verifier=step2_verifier,
    )
    print("\n=== Step 2 ===")
    for line in r2.trace:
        print(" ", line)
    if r2.response:
        print("  Reply:", r2.response.text.strip()[:180])

    print(f"\nFinal tracker state: {session.tracker.state()}")
    print(f"Final stable prefix hash: {session.frame.stable_prefix_hash()}")


if __name__ == "__main__":
    main()
