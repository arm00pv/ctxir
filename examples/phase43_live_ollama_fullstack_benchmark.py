"""Phase 43 Live Full-Stack Ollama Verification (`ctxir-flow` -> `ctxir-proxy` -> Ollama -> `ctxir-pulse` -> `ctxir-gate`).

Measures real cold vs. warm multi-agent handoff latency and verifies prefix stability,
OTLP span ingestion, and zero-PII audit logs against a live local Ollama server.

Usage:
    python examples/phase43_live_ollama_fullstack_benchmark.py --model lfm3-omni:32k
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import urllib.request
from pathlib import Path

from ctxir import (
    ContextFrame,
    CtxirProxyServer,
    CtxirPulseServer,
    FlowAgent,
    GateThresholds,
    PrefixFlow,
    ProviderEndpoint,
    ProxyConfig,
    PulseConfig,
    evaluate_gate,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="lfm3-omni:32k")
    args = parser.parse_args()

    # Large ~1,500-token immutable fleet prefix so local KV-cache speedup is measurable
    fleet_prefix = (
        "You are a concise systems engineer analyzing microservice telemetry, "
        "KV-cache prefix stability, and FinOps cost invariants. Always answer in 1 short sentence. "
    ) * 75
    root = ContextFrame().with_pinned_prefix("fleet-spec", fleet_prefix)

    with tempfile.TemporaryDirectory() as tmp:
        audit_path = Path(tmp) / "live_audit.jsonl"
        with CtxirPulseServer(PulseConfig(host="127.0.0.1", port=0, db_path=":memory:")) as pulse:
            with CtxirProxyServer(
                ProxyConfig(
                    upstream_base_url=args.ollama_url,
                    host="127.0.0.1",
                    port=0,
                    pricing_profile="vllm",
                    audit_log_path=str(audit_path),
                    otlp_endpoint=f"{pulse.base_url}/ingest/otlp",
                    otlp_service_name="live-ollama-bench",
                )
            ) as proxy:
                ep = ProviderEndpoint.ollama(base_url=proxy.base_url, timeout_secs=120.0)
                flow = PrefixFlow(root, pricing="vllm", max_steps=6)
                flow.add_agent(
                    FlowAgent(
                        name="planner",
                        role_prompt="State a 1-sentence plan to verify proxy health.",
                        endpoint=ep,
                        model=args.model,
                        max_tokens=32,
                        next_agent="reviewer",
                    )
                ).add_agent(
                    FlowAgent(
                        name="reviewer",
                        role_prompt="Confirm in 1 sentence whether the plan preserves KV-cache prefix.",
                        endpoint=ep,
                        model=args.model,
                        max_tokens=32,
                        next_agent="approver",
                    )
                ).add_agent(
                    FlowAgent(
                        name="approver",
                        role_prompt="Reply with 'APPROVED' and a 5-word reason.",
                        endpoint=ep,
                        model=args.model,
                        max_tokens=24,
                        next_agent=None,
                    )
                )

                res = flow.run("planner", "Verify local ctxir proxy deployment.")
                gate = evaluate_gate(
                    res.frames,
                    pricing="vllm",
                    thresholds=GateThresholds(min_hit_ratio=0.5, max_lint_errors=0),
                )

                # Wait briefly for async OTLP spans from proxy -> pulse
                for _ in range(20):
                    with urllib.request.urlopen(f"{pulse.base_url}/api/summary", timeout=5) as resp:
                        p_sum = json.loads(resp.read().decode("utf-8"))
                    if p_sum["total_events"] >= 3:
                        break
                    time.sleep(0.1)

                audit_lines = [l for l in audit_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                print(f"=== LIVE OLLAMA MULTI-AGENT E2E ({args.model}) ===")
                for s in res.steps:
                    print(
                        f"  Step {s.step_index} [{s.agent_name:8s}]: latency={s.latency_ms:4d}ms | "
                        f"sim_hit={s.prefix_hit_ratio * 100:5.1f}% | root_preserved={s.root_prefix_preserved} | "
                        f"out={s.output_text.strip()[:70]!r}"
                    )
                cold_ms = res.steps[0].latency_ms
                warm_avg_ms = sum(s.latency_ms for s in res.steps[1:]) / max(1, len(res.steps) - 1)
                speedup_pct = ((cold_ms - warm_avg_ms) / cold_ms * 100.0) if cold_ms > 0 else 0.0
                print(
                    f"Summary: cold={cold_ms}ms vs warm_avg={warm_avg_ms:.0f}ms ({speedup_pct:+.1f}% latency change) | "
                    f"overall_sim_hit={res.overall_hit_ratio * 100:.1f}% | gate_passed={gate.passed} | "
                    f"pulse_otlp_events={p_sum['total_events']} | audit_lines={len(audit_lines)}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
