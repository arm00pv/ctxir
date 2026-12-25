"""Phase 61 Live 4-Product Integration Demo: ctxir-proxy + ctxir-flow + ctxir-gate + ctxir-pulse.

Composes all four standalone `ctxir` ecosystem products in a single live run:
  1. Layer 3 `ctxir-pulse` (`PulseControlPlane`) collects live OTLP spans, tracks cluster health,
     and renders executive FinOps ROI JSON + CSV.
  2. Layer 1 `ctxir-proxy` (`CtxirProxyServer`) proxies requests to Ollama / cloud with
     `PrefixDiffHealer`, epoch tool compaction, and non-blocking OTLP push to `ctxir-pulse`.
  3. Layer 2A `ctxir-flow` (`Flow` + live MCP stdio repo tools + `flow.stream`) routes through
     `ctxir-proxy` with 100% shared BLAKE3 root prefix, typed `@dataclass` output, and live TTFT.
  4. Layer 2B `ctxir-gate` (`actions/ctxir-gate/gate_runner.py`) validates the exported
     `ctxir-flow.trace.v1` file and emits the PR Markdown gate report.

Usage:
    python examples/phase61_full_4product_live_e2e.py --mock
    python examples/phase61_full_4product_live_e2e.py --live-cloud --model deepseek-v4.1-flash:1214-cloud
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra_src in (
    REPO_ROOT / "packages" / "ctxir-flow" / "src",
    REPO_ROOT / "packages" / "ctxir-pulse" / "src",
):
    if extra_src.is_dir() and str(extra_src) not in sys.path:
        sys.path.insert(0, str(extra_src))

import ctxir  # noqa: E402
from ctxir_flow import Flow, Model  # noqa: E402
from ctxir_pulse import PulseControlPlane  # noqa: E402


@dataclass
class AuditDecision:
    approved: bool
    risk_score: int
    summary: str


def _start_mock_openai_upstream() -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    call_idx = {"n": 0}

    class _MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            call_idx["n"] += 1
            idx = call_idx["n"]
            if idx == 1:
                text = '{"approved": true, "risk_score": 14, "summary": "Deterministic prefix caching and rate limiting verified."}'
            elif idx == 2:
                text = "Release summary: added per-tenant rate limiting with verified 92% KV-cache reuse."
            else:
                text = "APPROVED"

            if body.get("stream"):
                sse = (
                    f'data: {json.dumps({"id": f"chatcmpl-{idx}", "model": body.get("model", "mock"), "choices": [{"index": 0, "delta": {"content": text}}]})}\n\n'
                    f'data: {json.dumps({"id": f"chatcmpl-{idx}", "model": body.get("model", "mock"), "choices": [], "usage": {"prompt_tokens": 1200, "completion_tokens": 24, "prompt_tokens_details": {"cached_tokens": 0 if idx == 1 else 1080}}})}\n\n'
                    "data: [DONE]\n\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return

            payload = json.dumps(
                {
                    "id": f"chatcmpl-{idx}",
                    "model": body.get("model", "mock"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 1200,
                        "completion_tokens": 24,
                        "prompt_tokens_details": {"cached_tokens": 0 if idx == 1 else 1080},
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockUpstream)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th, f"http://127.0.0.1:{srv.server_address[1]}"


def _http_json(url: str, payload: dict[str, Any] | None = None) -> Any:
    if payload is None:
        with urllib.request.urlopen(url, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_full_4product_e2e(
    *,
    live_cloud: bool = False,
    model_name: str = "deepseek-v4.1-flash:1214-cloud",
    ollama_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    mock_srv = None
    mock_th = None
    if live_cloud:
        upstream_url = ollama_url.rstrip("/")
        active_model_name = model_name
    else:
        mock_srv, mock_th, upstream_url = _start_mock_openai_upstream()
        active_model_name = "mock-763b"

    try:
        # 1. Start Layer 3: ctxir-pulse Control Plane
        with PulseControlPlane(ctxir.PulseConfig(host="127.0.0.1", port=0, db_path=":memory:")) as pulse:
            pulse_port = pulse._httpd.server_address[1]  # type: ignore[union-attr]  # noqa: SLF001
            pulse_base = f"http://127.0.0.1:{pulse_port}"
            otlp_url = f"{pulse_base}/ingest/otlp"

            # 2. Start Layer 1: ctxir-proxy Sidecar pushing OTLP to ctxir-pulse
            proxy_cfg = ctxir.ProxyConfig(
                host="127.0.0.1",
                port=0,
                upstream_base_url=upstream_url,
                otlp_endpoint=otlp_url,
                pricing_profile="vllm",
                compact_tool_chars=800,
                inject_stream_usage=True,
            )
            with ctxir.CtxirProxyServer(proxy_cfg) as proxy:
                proxy_base = f"http://127.0.0.1:{proxy.port}"

                # Register live ctxir-proxy cluster with ctxir-pulse & verify live health probe
                _http_json(
                    f"{pulse_base}/api/clusters/register",
                    {"name": "prod-edge-01", "proxy_url": proxy_base, "region": "us-east-1"},
                )
                clusters = _http_json(f"{pulse_base}/api/clusters?probe=1")["clusters"]
                assert clusters and clusters[0]["healthy"] is True

                # 3. Run Layer 2A: ctxir-flow streaming multi-agent workflow THROUGH ctxir-proxy
                shared_charter = "\n".join(
                    f"Enterprise Invariant {i:02d}: Enforce deterministic BLAKE3 prefix hashing, zero PII telemetry, and strict tenant rate limits."
                    for i in range(1, 70)
                )
                flow = Flow(
                    name="4product-pr-review",
                    shared_context=shared_charter,
                    model=Model.proxy(active_model_name, base_url=proxy_base, provider="openai"),
                    pricing_profile="vllm",
                    tenant="platform-eng",
                    pulse_url=otlp_url,
                )

                @flow.agent(output_type=AuditDecision)
                def security_auditor(ctx: Any) -> str:
                    """Audit the diff and return concise AuditDecision JSON."""
                    return ctx.task

                @flow.agent
                def release_summarizer(ctx: Any) -> str:
                    """Write a crisp 1-sentence changelog entry based on the audit."""
                    return ctx.task

                pr_diff = (
                    "PR #204: Added per-tenant token-bucket rate limiting to /v1/chat/completions.\n"
                    "+ if !limiter.allow(tenant, now) { return Response::too_many_requests(); }\n"
                )
                flow_result = None
                for evt in flow.stream(pr_diff):
                    if evt.kind == "flow_done":
                        flow_result = evt.result
                assert flow_result is not None
                assert flow_result.root_prefix_preserved

                # Give background OTLP push threads a moment to flush to SQLite
                time.sleep(0.35)

                # 4. Run Layer 2B: ctxir-gate against exported ctxir-flow.trace.v1
                with tempfile.TemporaryDirectory() as tmpdir:
                    trace_path = Path(tmpdir) / "run.ctxir-trace.json"
                    report_md_path = Path(tmpdir) / "gate-report.md"
                    flow_result.save_trace(trace_path)
                    gate_proc = subprocess.run(
                        [
                            sys.executable,
                            str(REPO_ROOT / "actions" / "ctxir-gate" / "gate_runner.py"),
                            str(trace_path),
                            "--baseline",
                            str(trace_path),
                            "--min-hit-ratio",
                            "0.70",
                            "--max-cost-usd",
                            "0.10",
                            "--markdown-out",
                            str(report_md_path),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    gate_passed = gate_proc.returncode == 0
                    gate_report_preview = report_md_path.read_text(encoding="utf-8") if report_md_path.is_file() else ""

                proxy_metrics = _http_json(f"{proxy_base}/metrics")
                pulse_report = _http_json(f"{pulse_base}/api/report?since_hours=24")

                return {
                    "mode": "live-cloud" if live_cloud else "mock",
                    "model": active_model_name,
                    "layer1_proxy": {
                        "requests_total": proxy_metrics.get("requests_total"),
                        "avg_cache_hit_ratio": proxy_metrics.get("avg_cache_hit_ratio"),
                        "avg_ttft_ms": proxy_metrics.get("avg_ttft_ms"),
                        "cluster_healthy": clusters[0]["healthy"],
                    },
                    "layer2a_flow": {
                        "root_prefix_hash": flow_result.root_prefix_hash[:16],
                        "root_prefix_preserved": flow_result.root_prefix_preserved,
                        "warm_sim_hit_pct": round(flow_result.avg_warm_sim_cache_hit_ratio * 100.0, 1),
                        "step_ttfts_ms": [s.ttft_ms for s in flow_result.steps],
                        "audit_decision": str(flow_result.output_of("security_auditor")),
                        "release_note": str(flow_result.output_of("release_summarizer"))[:140],
                    },
                    "layer2b_gate": {
                        "passed": gate_passed,
                        "report_bytes": len(gate_report_preview),
                    },
                    "layer3_pulse": {
                        "ingested_spans": pulse_report["totals"]["requests"],
                        "reconciled_hit_pct": round(pulse_report["totals"]["reconciled_hit_ratio"] * 100.0, 1),
                        "reconciled_cost_usd": pulse_report["totals"]["reconciled_cost_usd"],
                        "reconciled_savings_usd": pulse_report["totals"]["reconciled_savings_usd"],
                        "effective_discount_pct": pulse_report["totals"]["effective_discount_pct"],
                        "tenants": [t["tenant"] for t in pulse_report["by_tenant"]],
                    },
                }
    finally:
        if mock_srv is not None:
            mock_srv.shutdown()
            mock_srv.server_close()
        if mock_th is not None:
            mock_th.join(timeout=3.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 4-product ctxir ecosystem integration demo")
    parser.add_argument("--live-cloud", action="store_true", help="Call live Ollama / Ollama Cloud instead of mock")
    parser.add_argument("--mock", action="store_true", help="Run offline with deterministic mock upstream")
    parser.add_argument("--model", default="deepseek-v4.1-flash:1214-cloud")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    summary = run_full_4product_e2e(
        live_cloud=bool(args.live_cloud and not args.mock),
        model_name=args.model,
        ollama_url=args.ollama_url,
    )
    print(json.dumps(summary, indent=2))
    if not summary["layer2b_gate"]["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
