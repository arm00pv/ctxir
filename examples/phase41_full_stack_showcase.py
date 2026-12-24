"""One-command full-stack showcase of the complete `ctxir-*` product ecosystem.

Runs offline with zero API keys in ~2 seconds, demonstrating all 4 ecosystem layers:
  1. `ctxir-gate`  : Detects a PR cache-busting regression & quantifies auto-heal USD recovery
  2. `ctxir-flow`  : Executes a parallel multi-agent DAG preserving 100% of the shared root prefix
  3. `ctxir-proxy` <-> `ctxir-pulse` : Live closed-loop FinOps telemetry, HMAC webhook & policy push
  4. `ctxir-mesh`  : Region-aware load-shedding KV-affinity routing & KEDA/HPA scaling advice

Usage:
    python examples/phase41_full_stack_showcase.py
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ctxir import (
    ContextFrame,
    CtxirProxyServer,
    CtxirPulseServer,
    FlowParallelGroup,
    GateThresholds,
    MeshClusterRouter,
    MeshNode,
    PrefixFlow,
    ProxyConfig,
    PulseConfig,
    ToolDef,
    evaluate_gate,
    load_gate_frames,
)


def run_showcase() -> dict[str, Any]:
    results: dict[str, Any] = {}

    # ── 1. ctxir-gate: PR KV-cache & USD regression check ─────────────────────
    sys_prompt = (
        "You are an enterprise engineering assistant enforcing strict KV-cache stability "
        "and deterministic tool serialization across production multi-agent workflows. "
    ) * 55

    broken_trace = []
    history: list[dict[str, str]] = []
    for turn in range(4):
        history = [*history, {"role": "user", "content": f"Turn {turn}: summarize cluster health"}]
        broken_trace.append(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": f"{sys_prompt}\nrequest_id: req-{turn}\ntimestamp: 2026-12-24T12:00:0{turn}Z",
                    },
                    *history,
                ]
            }
        )
        history = [*history, {"role": "assistant", "content": f"Cluster status {turn}: healthy."}]

    broken_frames = load_gate_frames(broken_trace, auto_heal=False)
    healed_frames = load_gate_frames(broken_trace, auto_heal=True)
    gate_report = evaluate_gate(
        broken_frames,
        healed_frames=healed_frames,
        pricing="anthropic",
        thresholds=GateThresholds(min_hit_ratio=0.50, max_lint_errors=0),
    )
    results["gate"] = {
        "broken_passed": gate_report.passed,
        "broken_hit_ratio": round(gate_report.candidate.hit_ratio, 4),
        "healed_hit_ratio": round(gate_report.healed.hit_ratio if gate_report.healed else 0.0, 4),
        "broken_cost_usd": round(gate_report.candidate.actual_cost_usd, 6),
        "healed_cost_usd": round(gate_report.healed.actual_cost_usd if gate_report.healed else 0.0, 6),
    }

    # ── 2. ctxir-flow: Prefix-native parallel multi-agent DAG ─────────────────
    root_frame = (
        ContextFrame()
        .with_pinned_prefix("fleet-policy", sys_prompt)
        .with_tool_set(
            "ops-tools",
            [ToolDef("check_slo", "Query live SLO status", {"type": "object", "properties": {}})],
        )
        .with_memory_slice("architecture", "Edge proxies run on :8787 with HRW affinity routing.")
    )
    flow = PrefixFlow(root_frame, pricing="anthropic", max_steps=10)

    @flow.agent("intake", role_prompt="Normalize incident request.", next_agent="parallel_review")
    def intake(_frame: ContextFrame, state: Any) -> str:
        return f"TRIAGED: {state.user_input}"

    @flow.agent("security_reviewer", role_prompt="Verify zero-PII and auth invariants.")
    def security_reviewer(_frame: ContextFrame, _state: Any) -> dict[str, Any]:
        return {"output": "SECURITY_PASS", "sec_approved": True}

    @flow.agent("finops_reviewer", role_prompt="Verify daily USD budget headroom.")
    def finops_reviewer(_frame: ContextFrame, _state: Any) -> dict[str, Any]:
        return {"output": "FINOPS_PASS", "budget_approved": True}

    flow.add_parallel(
        FlowParallelGroup(
            name="parallel_review",
            agents=("security_reviewer", "finops_reviewer"),
            next_agent="synthesizer",
        )
    )

    @flow.agent("synthesizer", role_prompt="Produce final go/no-go decision.", next_agent=None)
    def synthesizer(_frame: ContextFrame, state: Any) -> str:
        return f"APPROVED | {state.step_outputs['parallel_review']}"

    flow_res = flow.run("intake", "Roll out v1.15.0 to production")
    flow_gate = evaluate_gate(
        flow_res.frames,
        pricing="anthropic",
        thresholds=GateThresholds(min_hit_ratio=0.60, max_lint_errors=0),
    )
    results["flow"] = {
        "steps": [s.agent_name for s in flow_res.steps],
        "all_root_prefixes_preserved": flow_res.all_root_prefixes_preserved,
        "overall_hit_ratio": round(flow_res.overall_hit_ratio, 4),
        "saved_usd": round(flow_res.total_saved_usd, 6),
        "gate_passed": flow_gate.passed,
    }

    # ── 3. ctxir-proxy <-> ctxir-pulse: Closed-loop FinOps & policy push ──────
    class _StubLlm(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            body = json.dumps(
                {
                    "id": "chatcmpl-showcase",
                    "object": "chat.completion",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "ready"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 6, "total_tokens": 1206},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _StubLlm)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            policy_file = Path(tmp) / "policy.json"
            policy_file.write_text(
                json.dumps({"default": {"allowed_models": ["gpt-4o"]}}), encoding="utf-8"
            )
            with CtxirPulseServer(
                PulseConfig(host="127.0.0.1", port=0, db_path=":memory:", webhook_secret="demo-secret")
            ) as pulse:
                with CtxirProxyServer(
                    ProxyConfig(
                        upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                        host="127.0.0.1",
                        port=0,
                        policy_file=str(policy_file),
                        pricing_profile="anthropic",
                        otlp_endpoint=f"{pulse.base_url}/ingest/otlp",
                        webhook_url=f"{pulse.base_url}/ingest/webhook",
                        webhook_secret="demo-secret",
                    )
                ) as proxy:
                    # Trigger a denied model call -> HMAC webhook fires to pulse
                    denied = urllib.request.Request(
                        f"{proxy.base_url}/v1/chat/completions",
                        data=json.dumps(
                            {"model": "claude-opus-4-5", "messages": [{"role": "user", "content": "hi"}]}
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json", "X-Ctxir-Tenant": "demo-team"},
                        method="POST",
                    )
                    try:
                        urllib.request.urlopen(denied, timeout=5)
                    except urllib.error.HTTPError:
                        pass

                    # Push updated policy centrally from pulse -> reloads proxy live
                    push = urllib.request.Request(
                        f"{pulse.base_url}/api/policies/push",
                        data=json.dumps(
                            {
                                "policy": {"default": {"allowed_models": ["gpt-4o", "claude-opus-4-5"]}},
                                "targets": [{"url": proxy.base_url, "policy_file": str(policy_file)}],
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(push, timeout=5) as resp:
                        push_res = json.loads(resp.read().decode("utf-8"))

                    # Wait briefly for async HMAC webhook delivery
                    alerts_count = 0
                    for _ in range(25):
                        with urllib.request.urlopen(f"{pulse.base_url}/api/alerts", timeout=5) as resp:
                            alerts_count = json.loads(resp.read().decode("utf-8"))["count"]
                        if alerts_count >= 1:
                            break
                        time.sleep(0.05)

                    results["pulse"] = {
                        "verified_alerts_received": alerts_count,
                        "policy_pushed_ok": bool(push_res.get("pushed") and push_res["results"][0]["ok"]),
                    }
    finally:
        upstream.shutdown()
        upstream.server_close()

    # ── 4. ctxir-mesh: Multi-region KV-affinity routing & HPA scaling advice ──
    mesh = MeshClusterRouter()
    mesh.register_node(MeshNode("us-gpu-1", "http://10.0.1.1:8000", region="us-east", kv_cache_utilization=0.35))
    mesh.register_node(MeshNode("us-gpu-2", "http://10.0.1.2:8000", region="us-east", kv_cache_utilization=0.30))
    mesh.register_node(MeshNode("eu-gpu-1", "http://10.0.2.1:8000", region="eu-west", kv_cache_utilization=0.20))

    r1 = mesh.route("prefix-fleet-001", preferred_region="us-east")
    mesh.update_node_load(r1.node_id, kv_cache_utilization=0.95)
    r2 = mesh.route("prefix-fleet-001", preferred_region="us-east", max_utilization=0.90)
    mesh.update_node_load("us-gpu-1", kv_cache_utilization=0.90)
    mesh.update_node_load("us-gpu-2", kv_cache_utilization=0.88)
    mesh.update_node_load("eu-gpu-1", kv_cache_utilization=0.85)
    scaling = mesh.evaluate_scaling(scale_up_kv_utilization=0.80)
    results["mesh"] = {
        "primary_node": r1.node_id,
        "spillover_node": r2.node_id,
        "spilled_over": r2.spilled_over,
        "scaling_action": scaling.action,
        "desired_replicas": scaling.desired_replicas,
    }
    return results


if __name__ == "__main__":
    summary = run_showcase()
    print("=== ctxir Full-Stack Ecosystem Showcase ===")
    print(
        f"1. ctxir-gate : broken hit={summary['gate']['broken_hit_ratio'] * 100:.1f}% (FAIL) -> "
        f"auto-healed hit={summary['gate']['healed_hit_ratio'] * 100:.1f}% "
        f"(${summary['gate']['broken_cost_usd']:.5f} -> ${summary['gate']['healed_cost_usd']:.5f})"
    )
    print(
        f"2. ctxir-flow : {' -> '.join(summary['flow']['steps'])} | "
        f"root_preserved={summary['flow']['all_root_prefixes_preserved']} | "
        f"hit={summary['flow']['overall_hit_ratio'] * 100:.1f}% | gate_passed={summary['flow']['gate_passed']}"
    )
    print(
        f"3. ctxir-pulse: verified_hmac_alerts={summary['pulse']['verified_alerts_received']} | "
        f"central_policy_push_ok={summary['pulse']['policy_pushed_ok']}"
    )
    print(
        f"4. ctxir-mesh : primary={summary['mesh']['primary_node']} -> spillover={summary['mesh']['spillover_node']} | "
        f"HPA advice={summary['mesh']['scaling_action']} (desired={summary['mesh']['desired_replicas']})"
    )
