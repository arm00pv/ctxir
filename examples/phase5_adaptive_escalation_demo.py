"""Phase 5 Demo: Typed Execution Budgets & Adaptive Decision-Model Escalation.

Routes a multi-step agent loop across local Ollama tiers (`lfm3-omni:latest` ->
`lfm3-omni:32k`) and a cloud frontier fallback (`claude-sonnet-4-20250514`),
enforcing typed execution budgets (steps, tokens, USD, wall-clock latency,
consecutive errors) while bridging directly into Phase 4 provider compilation.

Run (deterministic offline mode for CI):
    python examples/phase5_adaptive_escalation_demo.py

Run live against local Ollama (`http://127.0.0.1:11434/v1/chat/completions`):
    python examples/phase5_adaptive_escalation_demo.py --live-ollama
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

from ctxir import (
    ContextFrame,
    EscalationPolicy,
    EscalationRouter,
    ExecutionBudget,
    ExecutionTracker,
    ModelCandidate,
    PricingModel,
    StepOutcome,
    TaskSignals,
)


def call_ollama(compiled_request, base_url: str, timeout_secs: int = 180) -> tuple[str, int, int, int]:
    """Execute a Phase-4 compiled `vllm`/OpenAI-compatible request against local Ollama."""
    body = compiled_request.payload_json().encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers=compiled_request.headers,
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_secs) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    latency_ms = int((time.perf_counter() - t0) * 1000)
    text = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    prompt_toks = int(usage.get("prompt_tokens", compiled_request.estimated_tokens))
    completion_toks = int(usage.get("completion_tokens", max(1, len(text) // 4)))
    return text, prompt_toks, completion_toks, latency_ms


def build_router(
    fast_model: str = "lfm3-omni:latest",
    balanced_model: str = "lfm3-omni:32k",
    frontier_model: str = "claude-sonnet-4-20250514",
) -> EscalationRouter:
    return EscalationRouter(
        [
            ModelCandidate(
                fast_model,
                "vllm",
                "fast",
                PricingModel(0.05, 0.005, 0.05, 16),
                max_context_tokens=32_768,
                expected_latency_ms=400,
                supports_tools=True,
            ),
            ModelCandidate(
                balanced_model,
                "vllm",
                "balanced",
                PricingModel(0.15, 0.015, 0.15, 16),
                max_context_tokens=128_000,
                expected_latency_ms=1200,
                supports_tools=True,
            ),
            ModelCandidate(
                frontier_model,
                "anthropic",
                "frontier",
                PricingModel.anthropic_like(),
                max_context_tokens=200_000,
                expected_latency_ms=2500,
                supports_tools=True,
            ),
        ],
        EscalationPolicy(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ctxir Phase 5 adaptive escalation demo")
    parser.add_argument(
        "--live-ollama",
        action="store_true",
        help="Send compiled requests to local Ollama at http://localhost:11434",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://127.0.0.1:11434",
        help="Ollama base URL (default: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--fast-model",
        default="lfm3-omni:latest",
        help="Fast-tier local model name (default: lfm3-omni:latest)",
    )
    parser.add_argument(
        "--balanced-model",
        default="lfm3-omni:32k",
        help="Balanced-tier local model name (default: lfm3-omni:32k)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="HTTP timeout in seconds for --live-ollama (default: 120)",
    )
    args = parser.parse_args()

    router = build_router(fast_model=args.fast_model, balanced_model=args.balanced_model)
    budget = ExecutionBudget(
        max_steps=6,
        max_tokens=40_000,
        max_cost_usd=0.05,
        max_wall_time_ms=300_000 if args.live_ollama else 60_000,
        max_consecutive_errors=3,
    )
    tracker = ExecutionTracker(budget)

    frame = (
        ContextFrame()
        .with_pinned_prefix(
            "sys",
            "You are a concise SRE triage classifier. Always respond with valid JSON: "
            '{"severity": "low"|"high", "component": "<name>", "action": "<one sentence>"}.',
        )
        .with_turn(
            "u1",
            "user",
            "Pod vllm-worker-3 OOMKilled twice in 5 minutes with KV cache utilization at 99%.",
        )
        .upsert_ephemeral("clock", "2026-12-22T15:00:00Z")
    )

    scenarios = [
        ("Step 1: Initial triage (low complexity)", TaskSignals(complexity_score=0.20)),
        (
            "Step 2: Follow-up near boundary with warm KV cache",
            TaskSignals(complexity_score=0.50, cached_tier="fast", cached_prefix_ratio=0.90),
        ),
        (
            "Step 3: Schema check failed -> adaptive escalation",
            TaskSignals(complexity_score=0.35, verification_failed=True, cached_tier="fast"),
        ),
    ]

    for label, signals in scenarios:
        decision = router.decide(frame, signals, tracker)
        print(f"=== {label} ===")
        print(f"  Decision : {decision.action} -> {decision.selected_model} ({decision.selected_tier})")
        print(f"  Reason   : {decision.reason}")

        compiled = decision.compile_for_frame(frame, max_tokens=128)
        assert compiled is not None

        if args.live_ollama and decision.selected_provider == "vllm":
            reply, in_tok, out_tok, lat_ms = call_ollama(
                compiled, args.ollama_url, timeout_secs=args.timeout
            )
            print(f"  Live reply ({lat_ms}ms, {in_tok}->{out_tok} tok): {reply.strip()[:160]}")
            outcome = StepOutcome(
                decision.selected_model or "unknown",
                decision.selected_tier or "fast",
                input_tokens=in_tok,
                cached_tokens=int(in_tok * signals.cached_prefix_ratio),
                output_tokens=out_tok,
                cost_usd=decision.estimated_cost_usd,
                latency_ms=lat_ms,
                succeeded=(not signals.verification_failed) or decision.selected_tier != "fast",
            )
        else:
            sim_failed = label.startswith("Step 2")
            outcome = StepOutcome(
                decision.selected_model or "unknown",
                decision.selected_tier or "fast",
                input_tokens=compiled.estimated_tokens,
                cached_tokens=int(compiled.estimated_tokens * signals.cached_prefix_ratio),
                output_tokens=48,
                cost_usd=decision.estimated_cost_usd,
                latency_ms=350 if decision.selected_tier == "fast" else 900,
                succeeded=not sim_failed,
                error_kind="schema_validation_failed" if sim_failed else None,
            )

        state = tracker.record_step(outcome)
        print(f"  Tracker  : {state}\n")


if __name__ == "__main__":
    main()
