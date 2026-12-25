"""ctxir Python CLI (invoked via `ctxir` or `python -m ctxir`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from ctxir import (
    BpeTokenizer,
    CompileOptions,
    ContextFrame,
    CtxirProxyServer,
    CtxirPulseServer,
    GateThresholds,
    McpHttpProxyConfig,
    McpHttpProxyServer,
    McpSchemaRegistry,
    PrefixCacheSimulator,
    PricingModel,
    ProxyConfig,
    PulseConfig,
    SUPPORTED_FORMATS,
    SUPPORTED_TARGETS,
    TraceRecorder,
    build_attach_plan,
    canonicalize_mcp_tools,
    check_for_update,
    compare_workloads,
    discover_gate_suite_dir,
    evaluate_gate,
    evaluate_gate_suite,
    lint_sequence,
    load_gate_frames,
    load_gate_suite_config,
    parse_otlp_headers,
    perform_update,
    render_attach_output,
    run_doctor,
    run_mcp_stdio_proxy,
)


def _load_frame(path: str) -> ContextFrame:
    return ContextFrame.from_json(Path(path).read_text(encoding="utf-8"))


def _load_trace(path: str) -> list[ContextFrame]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a JSON array of ContextFrame objects")
    return [ContextFrame.from_json(json.dumps(item)) for item in raw]


def _pricing_by_name(name: str) -> PricingModel:
    if name == "vllm":
        return PricingModel.vllm_cluster()
    if name == "anthropic":
        return PricingModel.anthropic_like()
    if name == "openai":
        return PricingModel.openai_like()
    raise ValueError(f"unknown pricing preset: {name}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ctxir",
        description="Prefix-cache-safe Context IR CLI (lint, diff, sim, gate, mcp, compile, tokens, proxy, pulse, update)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_lint = sub.add_parser("lint", help="Lint a frame or trace JSON file")
    p_lint.add_argument("path", help="Path to frame or trace JSON file")
    p_lint.add_argument("--fail-on-error", action="store_true", help="Exit 2 on lint errors")
    p_lint.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_diff = sub.add_parser("diff", help="Compare KV-cache prefix reuse between two frames")
    p_diff.add_argument("left", help="Baseline frame JSON path")
    p_diff.add_argument("right", help="Candidate frame JSON path")
    p_diff.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_sim = sub.add_parser("sim", help="Simulate prefix-cache hits and cost savings on a trace")
    p_sim.add_argument("trace", help="Trace JSON array path")
    p_sim.add_argument("--baseline", help="Optional baseline trace JSON path for comparison")
    p_sim.add_argument(
        "--pricing", choices=["vllm", "anthropic", "openai"], default="vllm"
    )
    p_sim.add_argument("--capacity", type=int, default=500_000)
    p_sim.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_comp = sub.add_parser("compile", help="Compile a frame JSON into provider wire payload")
    p_comp.add_argument("frame", help="Frame JSON path")
    p_comp.add_argument(
        "--provider",
        required=True,
        choices=["openai", "openai_responses", "anthropic", "gemini", "bedrock_converse", "vllm"],
    )
    p_comp.add_argument("--model", required=True)
    p_comp.add_argument("--max-tokens", type=int, default=None)
    p_comp.add_argument("--headers", action="store_true", help="Include routing headers in output")

    p_tok = sub.add_parser(
        "tokens", help="Count tokens using a calibrated profile or exact .tiktoken BPE table"
    )
    p_tok.add_argument("frame", help="Frame JSON path")
    p_tok.add_argument(
        "--profile",
        choices=[
            "bytes_div4",
            "openai_cl100k",
            "anthropic_claude",
            "gemini_sentencepiece",
            "llama3_bpe",
        ],
        default="openai_cl100k",
    )
    p_tok.add_argument(
        "--tiktoken",
        default=None,
        help="Optional path to a .tiktoken BPE vocabulary rank file for exact token counting",
    )
    p_tok.add_argument(
        "--per-block-overhead",
        type=int,
        default=4,
        help="Per-block chat framing token overhead when using --tiktoken (default: 4)",
    )
    p_tok.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_proxy = sub.add_parser(
        "proxy",
        help="Run a local prefix-cache auto-healing HTTP reverse proxy (OpenAI/Anthropic)",
    )
    p_proxy.add_argument(
        "--host",
        default=None,
        help="Bind host (env: CTXIR_HOST, default: 127.0.0.1)",
    )
    p_proxy.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (env: CTXIR_PORT, default: 8787)",
    )
    p_proxy.add_argument(
        "--upstream",
        default=None,
        help="Upstream provider base URL (env: CTXIR_UPSTREAM, default: http://127.0.0.1:11434)",
    )
    p_proxy.add_argument(
        "--upstreams",
        default=None,
        help="Comma-separated upstream replica URLs for BLAKE3 Rendezvous KV-cache affinity routing (env: CTXIR_UPSTREAMS)",
    )
    p_proxy.add_argument(
        "--health-interval",
        type=float,
        default=None,
        help="Optional active background replica health-check interval in seconds (env: CTXIR_HEALTH_INTERVAL_S, default: 0=off)",
    )
    p_proxy.add_argument(
        "--health-path",
        default=None,
        help="HTTP path probed on each upstream replica (env: CTXIR_HEALTH_PATH, default: /health; empty=TCP only)",
    )
    p_proxy.add_argument(
        "--ca-cert",
        default=None,
        help="Optional PEM CA certificate bundle for internal-PKI HTTPS upstreams (env: CTXIR_CA_CERT)",
    )
    p_proxy.add_argument(
        "--otlp-endpoint",
        default=None,
        help="Optional OpenTelemetry OTLP/JSON traces collector URL (env: CTXIR_OTLP_ENDPOINT)",
    )
    p_proxy.add_argument(
        "--otlp-service-name",
        default=None,
        help="Service name for exported OTLP spans (env: CTXIR_OTLP_SERVICE_NAME, default: ctxir-proxy)",
    )
    p_proxy.add_argument(
        "--otlp-headers",
        default=None,
        help="Optional comma-separated Key=Value headers for SaaS OTLP collectors (env: CTXIR_OTLP_HEADERS)",
    )
    p_proxy.add_argument(
        "--rate-limit-rpm",
        type=int,
        default=None,
        help="Optional per-tenant LLM request rate limit in requests/minute (env: CTXIR_RATE_LIMIT_RPM, 0=off)",
    )
    p_proxy.add_argument(
        "--rate-limit-burst",
        type=int,
        default=None,
        help="Optional token-bucket burst size (env: CTXIR_RATE_LIMIT_BURST, 0=rpm)",
    )
    p_proxy.add_argument(
        "--proxy-api-key",
        default=None,
        help="Optional inbound proxy auth secret (X-Ctxir-Api-Key or Bearer; env: CTXIR_PROXY_API_KEY)",
    )
    p_proxy.add_argument(
        "--tenant-daily-tokens",
        type=int,
        default=None,
        help="Optional per-tenant rolling UTC-day input token quota (env: CTXIR_TENANT_DAILY_TOKENS, 0=off)",
    )
    p_proxy.add_argument(
        "--tenant-daily-budget-usd",
        type=float,
        default=None,
        help="Optional per-tenant rolling UTC-day USD spend cap (env: CTXIR_TENANT_DAILY_BUDGET_USD, 0=off)",
    )
    p_proxy.add_argument(
        "--pricing-profile",
        choices=["vllm", "openai", "anthropic"],
        default=None,
        help="Pricing profile for USD cost & cache-savings attribution (env: CTXIR_PRICING_PROFILE, default: vllm)",
    )
    p_proxy.add_argument(
        "--cors-origin",
        default=None,
        help="Optional CORS Access-Control-Allow-Origin for browser/IDE extensions (env: CTXIR_CORS_ORIGIN)",
    )
    p_proxy.add_argument(
        "--policy-file",
        default=None,
        help="Optional JSON file defining per-tenant policy tiers (rpm, burst, daily_tokens, allowed_models; env: CTXIR_POLICY_FILE)",
    )
    p_proxy.add_argument(
        "--policy-watch-interval",
        type=float,
        default=None,
        help="Optional background poll interval in seconds to auto hot-reload --policy-file on change (env: CTXIR_POLICY_WATCH_INTERVAL_S, 0=off)",
    )
    p_proxy.add_argument(
        "--state-file",
        default=None,
        help="Optional JSON file path to persist rolling UTC-day per-tenant token usage across restarts (env: CTXIR_STATE_FILE)",
    )
    p_proxy.add_argument(
        "--audit-log",
        default=None,
        help="Optional JSONL file path for sanitized governance audit logs (env: CTXIR_AUDIT_LOG)",
    )
    p_proxy.add_argument(
        "--webhook-url",
        default=None,
        help="Optional HTTP(S) webhook URL for non-blocking governance events (env: CTXIR_WEBHOOK_URL)",
    )
    p_proxy.add_argument(
        "--webhook-secret",
        default=None,
        help="Optional HMAC-SHA256 signing secret for X-Ctxir-Signature-256 webhook headers (env: CTXIR_WEBHOOK_SECRET)",
    )
    p_proxy.add_argument(
        "--anthropic-ttl",
        choices=["5m", "1h"],
        default=None,
        help="Optional Anthropic prompt-cache TTL (env: CTXIR_ANTHROPIC_TTL, 5m or 1h)",
    )
    p_proxy.add_argument(
        "--strict-lint",
        action="store_true",
        default=None,
        help="Reject requests with lint errors (HTTP 422) instead of forwarding",
    )
    p_proxy.add_argument(
        "--no-extract-volatile",
        action="store_true",
        help="Disable auto-extraction of volatile timestamps/request_ids from system prompts",
    )
    p_proxy.add_argument(
        "--trace-jsonl",
        default=None,
        help="Optional JSONL path to record structured proxy telemetry events (env: CTXIR_TRACE_JSONL)",
    )
    p_proxy.add_argument(
        "--debug-requests",
        action="store_true",
        default=None,
        help="Print sanitized metadata-only request diagnostics to stderr (zero PII/secrets, env: CTXIR_DEBUG_REQUESTS)",
    )
    p_proxy.add_argument(
        "--no-auto-diff-heal",
        action="store_true",
        help="Disable stateful zero-regex diff-based dynamic system-prompt healing (env: CTXIR_NO_AUTO_DIFF_HEAL)",
    )
    p_proxy.add_argument(
        "--compact-tool-chars",
        type=int,
        default=None,
        help="Enable epoch-pinned prefix-safe compaction for stale tool outputs larger than N chars (env: CTXIR_COMPACT_TOOL_CHARS)",
    )
    p_proxy.add_argument(
        "--compact-above-tokens",
        type=int,
        default=None,
        help="Only activate epoch tool compaction once raw prompt exceeds N tokens (sticky num_ctx guard, env: CTXIR_COMPACT_ABOVE_TOKENS)",
    )
    p_proxy.add_argument(
        "--prefix-affinity-queue",
        action="store_true",
        default=None,
        help="Coalesce concurrent local LLM requests sharing the same KV prefix before different-prefix waiters (env: CTXIR_PREFIX_AFFINITY_QUEUE)",
    )
    p_proxy.add_argument(
        "--fallback-upstream",
        default=None,
        help="Optional cloud/secondary upstream URL for context-overflow or 502/503/504 spillover (env: CTXIR_FALLBACK_UPSTREAM)",
    )
    p_proxy.add_argument(
        "--spillover-above-tokens",
        type=int,
        default=None,
        help="Spillover to --fallback-upstream whenever healed prompt exceeds N tokens (env: CTXIR_SPILLOVER_ABOVE_TOKENS)",
    )
    p_proxy.add_argument(
        "--fallback-model",
        default=None,
        help="Optional model override applied when routing via --fallback-upstream (env: CTXIR_FALLBACK_MODEL)",
    )
    p_proxy.add_argument(
        "--inject-stream-usage",
        action="store_true",
        default=None,
        help="Auto-inject stream_options.include_usage=true on streaming OpenAI chat calls (env: CTXIR_INJECT_STREAM_USAGE)",
    )

    p_upd = sub.add_parser(
        "update",
        help="Check for or install the latest ctxir release from GitHub Releases",
    )
    p_upd.add_argument(
        "--check",
        action="store_true",
        help="Only check whether a newer release is available without installing",
    )
    p_upd.add_argument(
        "--version",
        default=None,
        help="Optional specific release tag to install (e.g. v0.7.0)",
    )
    p_upd.add_argument(
        "--repo",
        default="arm00pv/ctxir",
        help="GitHub repository slug (default: arm00pv/ctxir)",
    )
    p_upd.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the pip upgrade command without executing it",
    )
    p_upd.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_gate = sub.add_parser(
        "gate",
        help="Run ctxir-gate KV-cache & USD regression checks for CI / Pull Requests",
    )
    p_gate.add_argument(
        "candidate",
        nargs="?",
        default=None,
        help="Candidate trace JSON/JSONL, ContextFrame JSON, or directory of traces",
    )
    p_gate.add_argument("--suite-config", default=None, help="Path to a multi-suite ctxir-gate.json config")
    p_gate.add_argument("--baseline", default=None, help="Optional baseline trace path or directory for cost/prefix diff")
    p_gate.add_argument(
        "--pricing",
        choices=["vllm", "openai", "anthropic"],
        default="anthropic",
        help="Pricing profile for USD simulation (default: anthropic)",
    )
    p_gate.add_argument("--input-per-million", type=float, default=None, help="Custom uncached input USD per 1M tokens")
    p_gate.add_argument("--cached-per-million", type=float, default=None, help="Custom cached input USD per 1M tokens")
    p_gate.add_argument("--capacity", type=int, default=500_000, help="Simulator KV cache capacity in tokens")
    p_gate.add_argument(
        "--min-hit-ratio",
        type=float,
        default=0.0,
        help="Minimum required KV-cache hit ratio in [0.0, 1.0] (default: 0.0)",
    )
    p_gate.add_argument(
        "--max-cost-increase-pct",
        type=float,
        default=None,
        help="Maximum allowed cost increase percentage vs --baseline (e.g. 10.0)",
    )
    p_gate.add_argument(
        "--max-lint-errors",
        type=int,
        default=0,
        help="Maximum allowed lint errors (-1 disables lint gating; default: 0)",
    )
    p_gate.add_argument(
        "--auto-heal",
        action="store_true",
        help="Apply auto-heal volatile line extraction when loading candidate messages",
    )
    p_gate.add_argument(
        "--compare-healed",
        action="store_true",
        help="Also simulate auto-healed candidate frames to report recoverable savings",
    )
    p_gate.add_argument(
        "--markdown-out",
        default=None,
        help="Optional path to write a Pull Request Markdown report (e.g. report.md)",
    )
    p_gate.add_argument(
        "--junit-out",
        default=None,
        help="Optional path to write a JUnit XML report for CI test annotations (e.g. junit.xml)",
    )
    p_gate.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_pulse = sub.add_parser(
        "pulse",
        help="Run the ctxir-pulse self-hosted FinOps collector & policy control plane server",
    )
    p_pulse.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_pulse.add_argument("--port", type=int, default=8790, help="Bind port (default: 8790)")
    p_pulse.add_argument("--db", default="ctxir-pulse.sqlite3", help="SQLite database path (default: ctxir-pulse.sqlite3)")
    p_pulse.add_argument("--webhook-secret", default=None, help="Optional HMAC-SHA256 secret to verify /ingest/webhook")
    p_pulse.add_argument("--admin-api-key", default=None, help="Optional X-Ctxir-Api-Key protecting /api/* and /ingest/audit")
    p_pulse.add_argument("--cors-origin", default=None, help="Optional CORS Access-Control-Allow-Origin")
    p_pulse.add_argument("--alert-webhook-url", default=None, help="Optional outbound alert webhook URL (Slack/Discord/PagerDuty)")
    p_pulse.add_argument("--alert-min-hit-ratio", type=float, default=None, help="Optional KV-cache hit ratio threshold below which an alert fires")
    p_pulse.add_argument("--alert-max-tenant-cost-usd", type=float, default=None, help="Optional per-tenant USD spend cap above which a critical FinOps alert fires")
    p_pulse.add_argument("--alert-max-latency-ms", type=float, default=None, help="Optional span latency threshold (ms) above which a warning anomaly alert fires")

    p_mcp = sub.add_parser(
        "mcp",
        help="Pin, drift-check, or live-proxy deterministic MCP tool schemas (ctxir-mcp.lock.json)",
    )
    mcp_sub = p_mcp.add_subparsers(dest="mcp_action", required=True)

    p_mcp_pin = mcp_sub.add_parser("pin", help="Canonicalize and pin MCP tools into a lockfile")
    p_mcp_pin.add_argument("tools_file", help="Path to MCP tools/list JSON or tool array file")
    p_mcp_pin.add_argument("--lock", required=True, help="Path to ctxir-mcp.lock.json lockfile")
    p_mcp_pin.add_argument("--name", default="default", help="MCP server name in lockfile (default: default)")
    p_mcp_pin.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_mcp_chk = mcp_sub.add_parser("check", help="Check an MCP tools JSON file for cache-busting drift against lockfile")
    p_mcp_chk.add_argument("tools_file", help="Path to MCP tools/list JSON or tool array file")
    p_mcp_chk.add_argument("--lock", required=True, help="Path to ctxir-mcp.lock.json lockfile")
    p_mcp_chk.add_argument("--name", default="default", help="MCP server name in lockfile (default: default)")
    p_mcp_chk.add_argument("--fail-on-drift", action="store_true", help="Exit 1 when drift is detected")
    p_mcp_chk.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_mcp_proxy = mcp_sub.add_parser(
        "proxy",
        help="Run a live canonicalizing MCP stdio or HTTP JSON-RPC proxy bridge",
    )
    p_mcp_proxy.add_argument("--lock", default=None, help="Optional path to ctxir-mcp.lock.json lockfile")
    p_mcp_proxy.add_argument("--name", default="default", help="MCP server name in lockfile (default: default)")
    p_mcp_proxy.add_argument("--strict-lock", action="store_true", help="Block drifted tools/list responses with JSON-RPC error -32001")
    p_mcp_proxy.add_argument("--auto-pin", action="store_true", help="Automatically write lockfile on first tools/list if server is unpinned")
    p_mcp_proxy.add_argument("--upstream", default=None, help="HTTP MCP upstream URL (runs HTTP proxy instead of stdio)")
    p_mcp_proxy.add_argument("--host", default="127.0.0.1", help="HTTP proxy bind host (default: 127.0.0.1)")
    p_mcp_proxy.add_argument("--port", type=int, default=8792, help="HTTP proxy bind port (default: 8792)")
    p_mcp_proxy.add_argument("server_cmd", nargs=argparse.REMAINDER, help="Stdio MCP server command (after --)")

    p_doc = sub.add_parser(
        "doctor",
        help="Run preflight diagnostics for Ollama/vLLM/OpenAI upstreams, ctxir-proxy, and coding harnesses",
    )
    p_doc.add_argument("--upstream", default="http://127.0.0.1:11434", help="Upstream LLM URL (default: http://127.0.0.1:11434)")
    p_doc.add_argument("--proxy", default=None, help="Optional running ctxir-proxy URL (e.g. http://127.0.0.1:8787)")
    p_doc.add_argument("--api-key", default=None, help="Optional X-Ctxir-Api-Key for proxy /ui/inspect check")
    p_doc.add_argument("--model", default=None, help="Optional model name to verify against upstream catalog")
    p_doc.add_argument("--timeout", type=float, default=5.0, help="HTTP probe timeout in seconds (default: 5.0)")
    p_doc.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON diagnostic report")

    p_att = sub.add_parser(
        "attach",
        help="Generate ready-to-run ctxir-proxy commands and env vars for Claude Code, Cursor, Aider, OpenAI, Ollama & ctxir-flow",
    )
    p_att.add_argument("target", choices=list(SUPPORTED_TARGETS), help="Target coding harness or SDK")
    p_att.add_argument("--proxy-url", default="http://127.0.0.1:8787", help="Local ctxir-proxy URL")
    p_att.add_argument("--upstream", default=None, help="Optional upstream LLM URL override")
    p_att.add_argument("--pulse-url", default=None, help="Optional ctxir-pulse OTLP endpoint")
    p_att.add_argument("--compact-tool-chars", type=int, default=600, help="Recommended tool compaction threshold (default: 600)")
    p_att.add_argument("--format", dest="output_format", choices=list(SUPPORTED_FORMATS), default="text", help="Output format")
    p_att.add_argument("--no-probe", action="store_true", help="Skip probing local Ollama /api/tags")

    args = parser.parse_args(argv)

    if args.command == "lint":
        raw_text = Path(args.path).read_text(encoding="utf-8").lstrip()
        if raw_text.startswith("["):
            frames = _load_trace(args.path)
            rep = lint_sequence(frames)
            out = {
                "transitions_checked": rep.transitions_checked,
                "average_prefix_hit_ratio": rep.average_prefix_hit_ratio,
                "wasted_prefill_tokens": rep.wasted_prefill_tokens,
                "has_errors": rep.has_errors,
                "findings": [
                    {
                        "code": f.code,
                        "severity": f.severity,
                        "block_id": f.block_id,
                        "stratum": f.stratum,
                        "step_index": f.step_index,
                        "message": f.message,
                        "suggestion": f.suggestion,
                    }
                    for f in rep.findings
                ],
            }
            if args.as_json:
                print(json.dumps(out, indent=2))
            else:
                print(
                    f"Sequence lint ({len(frames)} frames): avg_hit={rep.average_prefix_hit_ratio * 100:.1f}%, "
                    f"wasted_tokens={rep.wasted_prefill_tokens}, findings={len(rep.findings)}"
                )
            return 2 if (args.fail_on_error and rep.has_errors) else 0
        else:
            frame = _load_frame(args.path)
            rep = frame.lint()
            out = {
                "has_errors": rep.has_errors,
                "is_clean": rep.is_clean,
                "findings": [
                    {
                        "code": f.code,
                        "severity": f.severity,
                        "block_id": f.block_id,
                        "stratum": f.stratum,
                        "message": f.message,
                        "suggestion": f.suggestion,
                    }
                    for f in rep.findings
                ],
            }
            if args.as_json:
                print(json.dumps(out, indent=2))
            else:
                print(
                    f"Frame lint ({len(frame)} blocks): findings={len(rep.findings)}, has_errors={rep.has_errors}"
                )
            return 2 if (args.fail_on_error and rep.has_errors) else 0

    if args.command == "diff":
        left = _load_frame(args.left)
        right = _load_frame(args.right)
        cmp = left.compare_prefix(right)
        div = cmp.first_divergence
        out = {
            "matched_blocks": cmp.matched_blocks,
            "total_right_blocks": cmp.total_right_blocks,
            "matched_tokens": cmp.matched_tokens,
            "total_right_tokens": cmp.total_right_tokens,
            "prefix_hit_ratio": cmp.prefix_hit_ratio,
            "first_divergence": (
                None
                if div is None
                else {
                    "index": div.index,
                    "reason": div.reason,
                    "left_block_id": div.left_block_id,
                    "right_block_id": div.right_block_id,
                }
            ),
        }
        if args.as_json:
            print(json.dumps(out, indent=2))
        else:
            print(
                f"Prefix match: {cmp.matched_blocks}/{cmp.total_right_blocks} blocks, "
                f"{cmp.prefix_hit_ratio * 100:.1f}% hit ratio"
            )
        return 0

    if args.command == "sim":
        pricing = _pricing_by_name(args.pricing)
        frames = _load_trace(args.trace)
        if args.baseline:
            base = _load_trace(args.baseline)
            cmp = compare_workloads(base, frames, capacity_tokens=args.capacity, pricing=pricing)
            out = {
                "baseline_hit_ratio": cmp.baseline.overall_hit_ratio,
                "optimized_hit_ratio": cmp.optimized.overall_hit_ratio,
                "hit_ratio_delta": cmp.hit_ratio_delta,
                "prefill_tokens_saved": cmp.prefill_tokens_saved,
                "baseline_cost_usd": cmp.baseline.total_actual_cost_usd,
                "optimized_cost_usd": cmp.optimized.total_actual_cost_usd,
                "cost_reduction_pct": cmp.cost_reduction_pct,
            }
            if args.as_json:
                print(json.dumps(out, indent=2))
            else:
                print(
                    f"Hit ratio: {cmp.baseline.overall_hit_ratio * 100:.1f}% -> "
                    f"{cmp.optimized.overall_hit_ratio * 100:.1f}% | "
                    f"Cost cut: {cmp.cost_reduction_pct:.1f}%"
                )
        else:
            sim = PrefixCacheSimulator(capacity_tokens=args.capacity, pricing=pricing)
            summary = sim.eval_batch(frames)
            out = {
                "total_requests": summary.total_requests,
                "overall_hit_ratio": summary.overall_hit_ratio,
                "total_cached_tokens": summary.total_cached_tokens,
                "total_tokens": summary.total_tokens,
                "total_actual_cost_usd": summary.total_actual_cost_usd,
                "cost_reduction_pct": summary.cost_reduction_pct,
            }
            if args.as_json:
                print(json.dumps(out, indent=2))
            else:
                print(
                    f"Simulation ({summary.total_requests} calls): "
                    f"hit={summary.overall_hit_ratio * 100:.1f}%, "
                    f"cost=${summary.total_actual_cost_usd:.5f} ({summary.cost_reduction_pct:.1f}% saved)"
                )
        return 0

    if args.command == "compile":
        frame = _load_frame(args.frame)
        opts = CompileOptions(args.model, max_tokens=args.max_tokens)
        req = frame.compile(args.provider, opts)
        if args.headers:
            print(
                json.dumps(
                    {
                        "provider": req.provider,
                        "model": req.model,
                        "headers": req.headers,
                        "payload": req.payload,
                        "warnings": req.warnings,
                    },
                    indent=2,
                )
            )
        else:
            print(req.payload_json())
        return 0

    if args.command == "tokens":
        frame = _load_frame(args.frame)
        if args.tiktoken:
            bpe = BpeTokenizer.from_tiktoken_file(
                args.tiktoken,
                args.tiktoken,
                per_block_overhead=args.per_block_overhead,
            )
            rep = bpe.count_frame(frame)
        else:
            rep = frame.count_tokens(args.profile)
        out = {
            "profile": rep.profile,
            "total_tokens": rep.total_tokens,
            "block_tokens": [{"block_id": bid, "tokens": n} for bid, n in rep.block_tokens],
        }
        if args.as_json:
            print(json.dumps(out, indent=2))
        else:
            print(f"Token count (profile={rep.profile}): {rep.total_tokens} total tokens")
            for bid, n in rep.block_tokens:
                print(f"  {bid:<24} {n:>8}")
        return 0

    if args.command == "proxy":
        recorder = TraceRecorder(jsonl_path=args.trace_jsonl) if args.trace_jsonl else None
        upstreams_list = (
            [u.strip() for u in args.upstreams.split(",") if u.strip()]
            if args.upstreams
            else None
        )
        cfg = ProxyConfig.from_env(
            upstream_base_url=args.upstream,
            upstream_base_urls=upstreams_list,
            host=args.host,
            port=args.port,
            extract_volatile_ephemerals=False if args.no_extract_volatile else None,
            strict_lint=True if args.strict_lint else None,
            anthropic_cache_ttl=args.anthropic_ttl,
            health_check_interval_s=args.health_interval,
            health_check_path=args.health_path,
            ca_cert_path=args.ca_cert,
            otlp_endpoint=args.otlp_endpoint,
            otlp_service_name=args.otlp_service_name,
            otlp_headers=parse_otlp_headers(args.otlp_headers) if args.otlp_headers else None,
            rate_limit_rpm=args.rate_limit_rpm,
            rate_limit_burst=args.rate_limit_burst,
            proxy_api_key=args.proxy_api_key,
            tenant_daily_tokens=args.tenant_daily_tokens,
            tenant_daily_budget_usd=args.tenant_daily_budget_usd,
            pricing_profile=args.pricing_profile,
            cors_allow_origin=args.cors_origin,
            policy_file=args.policy_file,
            policy_watch_interval_s=args.policy_watch_interval,
            state_file=args.state_file,
            audit_log_path=args.audit_log,
            webhook_url=args.webhook_url,
            webhook_secret=args.webhook_secret,
            debug_requests=True if args.debug_requests else None,
            auto_diff_heal=False if args.no_auto_diff_heal else None,
            compact_tool_chars=args.compact_tool_chars,
            compact_above_tokens=args.compact_above_tokens,
            prefix_affinity_queue=True if args.prefix_affinity_queue else None,
            fallback_upstream=args.fallback_upstream,
            spillover_above_tokens=args.spillover_above_tokens,
            fallback_model=args.fallback_model,
            inject_stream_usage=True if args.inject_stream_usage else None,
            trace_recorder=recorder,
        )
        server = CtxirProxyServer(cfg)
        print(
            f"ctxir proxy listening on {server.base_url} -> upstream {cfg.upstream_base_url} "
            f"(ui: {server.base_url}/ui, health: {server.base_url}/health, "
            f"prometheus: {server.base_url}/metrics/prometheus)",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
        return 0

    if args.command == "update":
        chk = check_for_update(repo=args.repo, target_version=args.version)
        out = {
            "current_version": chk.current_version,
            "latest_version": chk.latest_version,
            "update_available": chk.update_available,
            "asset_name": chk.asset_name,
            "download_url": chk.download_url,
            "release_url": chk.release_url,
        }
        if args.check:
            if args.as_json:
                print(json.dumps(out, indent=2))
            elif chk.update_available:
                print(
                    f"Update available: {chk.current_version} -> {chk.latest_version} "
                    f"(asset: {chk.asset_name})"
                )
            else:
                print(f"ctxir {chk.current_version} is up to date (latest: {chk.latest_version}).")
            return 0

        if not chk.update_available and not args.version:
            if args.as_json:
                print(json.dumps(out, indent=2))
            else:
                print(f"ctxir {chk.current_version} is already up to date.")
            return 0

        cmd = perform_update(chk, dry_run=args.dry_run)
        if args.as_json:
            out["command"] = cmd
            print(json.dumps(out, indent=2))
        elif args.dry_run:
            print(f"[dry-run] Would run: {' '.join(cmd)}")
        else:
            print(f"Updated ctxir to {chk.latest_version} successfully.")
        return 0

    if args.command == "gate":
        max_lint = None if args.max_lint_errors < 0 else args.max_lint_errors
        if args.suite_config or (args.candidate and Path(args.candidate).is_dir()):
            if args.suite_config:
                cases = load_gate_suite_config(args.suite_config)
            else:
                cases = discover_gate_suite_dir(
                    args.candidate,
                    baseline_dir=args.baseline,
                    pricing=args.pricing,
                    min_hit_ratio=args.min_hit_ratio,
                    max_cost_increase_pct=args.max_cost_increase_pct,
                    max_lint_errors=max_lint,
                    auto_heal=args.auto_heal,
                    compare_healed=args.compare_healed,
                )
            suite_rep = evaluate_gate_suite(cases, capacity_tokens=args.capacity)
            if args.markdown_out:
                Path(args.markdown_out).write_text(suite_rep.to_markdown(), encoding="utf-8")
            if args.junit_out:
                Path(args.junit_out).write_text(suite_rep.to_junit_xml(), encoding="utf-8")
            if args.as_json:
                print(json.dumps(suite_rep.to_dict(), indent=2))
            else:
                status = "PASS" if suite_rep.passed else "FAIL"
                print(
                    f"ctxir-gate suite {status}: {suite_rep.passed_cases}/{suite_rep.total_cases} passed, "
                    f"cost=${suite_rep.total_candidate_cost_usd:.6f}, saved=${suite_rep.total_saved_usd:.6f}"
                )
            return 0 if suite_rep.passed else 1

        if not args.candidate:
            raise SystemExit("ctxir gate requires a candidate path or --suite-config")

        cand_frames = load_gate_frames(args.candidate, auto_heal=args.auto_heal)
        base_frames = (
            load_gate_frames(args.baseline, auto_heal=args.auto_heal) if args.baseline else None
        )
        healed_frames = (
            load_gate_frames(args.candidate, auto_heal=True) if args.compare_healed else None
        )
        report = evaluate_gate(
            cand_frames,
            baseline_frames=base_frames,
            healed_frames=healed_frames,
            pricing=args.pricing,
            input_per_million_usd=args.input_per_million,
            cached_input_per_million_usd=args.cached_per_million,
            capacity_tokens=args.capacity,
            thresholds=GateThresholds(
                min_hit_ratio=args.min_hit_ratio,
                max_cost_increase_pct=args.max_cost_increase_pct,
                max_lint_errors=max_lint,
            ),
        )
        if args.markdown_out:
            Path(args.markdown_out).write_text(report.to_markdown(), encoding="utf-8")
        if args.junit_out:
            Path(args.junit_out).write_text(
                report.to_junit_xml(case_name=Path(args.candidate).name), encoding="utf-8"
            )
        if args.as_json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            status = "PASS" if report.passed else "FAIL"
            print(
                f"ctxir-gate {status}: hit={report.candidate.hit_ratio * 100:.1f}%, "
                f"cost=${report.candidate.actual_cost_usd:.6f}, "
                f"lint_errors={report.candidate.lint_errors}, "
                f"violations={len(report.violations)}"
            )
            for v in report.violations:
                print(f"  - {v}")
        return 0 if report.passed else 1

    if args.command == "pulse":
        pulse_cfg = PulseConfig(
            host=args.host,
            port=args.port,
            db_path=args.db,
            webhook_secret=args.webhook_secret,
            admin_api_key=args.admin_api_key,
            cors_allow_origin=args.cors_origin,
            alert_webhook_url=args.alert_webhook_url,
            alert_min_hit_ratio=args.alert_min_hit_ratio,
            alert_max_tenant_cost_usd=args.alert_max_tenant_cost_usd,
            alert_max_latency_ms=args.alert_max_latency_ms,
        )
        server = CtxirPulseServer(pulse_cfg)
        print(
            f"ctxir-pulse listening on http://{pulse_cfg.host}:{pulse_cfg.port} "
            f"(db={pulse_cfg.db_path}, ui=/ui)",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
        return 0

    if args.command == "mcp":
        if args.mcp_action == "proxy":
            reg = (
                McpSchemaRegistry.load_lockfile(args.lock)
                if (args.lock and Path(args.lock).is_file())
                else McpSchemaRegistry()
            )
            if args.upstream:
                cfg = McpHttpProxyConfig(
                    upstream_url=args.upstream,
                    host=args.host,
                    port=args.port,
                    server_name=args.name,
                    strict_lock=args.strict_lock,
                    lockfile_path=args.lock,
                )
                srv = McpHttpProxyServer(cfg, registry=reg)
                print(
                    f"ctxir-mcp HTTP proxy listening on {srv.base_url} -> {cfg.upstream_url} "
                    f"(server={cfg.server_name}, strict_lock={cfg.strict_lock})",
                    flush=True,
                )
                try:
                    srv.serve_forever()
                except KeyboardInterrupt:
                    pass
                finally:
                    srv.shutdown()
                return 0

            cmd = list(args.server_cmd or [])
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            if not cmd:
                raise SystemExit("ctxir mcp proxy requires either --upstream <url> or -- <mcp-server-cmd>")
            return run_mcp_stdio_proxy(
                cmd,
                registry=reg,
                server_name=args.name,
                strict_lock=args.strict_lock,
                auto_pin_path=args.lock if args.auto_pin else None,
            )

        raw_tools = json.loads(Path(args.tools_file).read_text(encoding="utf-8"))
        snap = canonicalize_mcp_tools(raw_tools, server_name=args.name)
        lock_path = Path(args.lock)
        if args.mcp_action == "pin":
            reg = McpSchemaRegistry.load_lockfile(lock_path) if lock_path.exists() else McpSchemaRegistry()
            reg.pin(snap)
            reg.save_lockfile(lock_path)
            if args.as_json:
                print(json.dumps(snap.to_dict(), indent=2))
            else:
                print(
                    f"Pinned MCP server `{snap.server_name}` ({snap.tool_count} tools, "
                    f"blake3={snap.fingerprint_blake3[:16]}) -> {lock_path}"
                )
            return 0
        reg = McpSchemaRegistry.load_lockfile(lock_path)
        drift = reg.check_drift(snap)
        if args.as_json:
            print(json.dumps(drift.to_dict(), indent=2))
        else:
            status = "DRIFT" if drift.drifted else "CLEAN"
            print(
                f"ctxir-mcp {status} (`{drift.server_name}`): "
                f"added={len(drift.added_tools)}, removed={len(drift.removed_tools)}, "
                f"modified={len(drift.modified_tools)}"
            )
        return 1 if (args.fail_on_drift and drift.drifted) else 0

    if args.command == "doctor":
        rep = run_doctor(
            upstream=args.upstream,
            proxy=args.proxy,
            api_key=args.api_key,
            model=args.model,
            timeout_s=args.timeout,
        )
        if args.as_json:
            print(json.dumps(rep.to_dict(), indent=2))
        else:
            overall = "HEALTHY" if rep.healthy else "ISSUES FOUND"
            print(f"ctxir doctor — {overall} (upstream={rep.upstream})")
            for chk in rep.checks:
                tag = chk.status.upper()
                print(f"  [{tag:4s}] {chk.name}: {chk.detail}")
                if chk.remediation:
                    print(f"         -> {chk.remediation}")
            print("  Harness env:")
            for k, v in rep.harness_env.items():
                print(f"    {k}={v}")
        return 0 if rep.healthy else 1

    if args.command == "attach":
        plan = build_attach_plan(
            args.target,
            proxy_url=args.proxy_url,
            upstream_url=args.upstream,
            pulse_url=args.pulse_url,
            compact_tool_chars=args.compact_tool_chars,
            probe_ollama=not args.no_probe,
        )
        print(render_attach_output(plan, fmt=args.output_format))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
