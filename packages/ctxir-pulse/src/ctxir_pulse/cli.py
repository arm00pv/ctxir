"""CLI for standalone `ctxir-pulse` (`serve`, `report`, `register`, `demo`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import ctxir
from ctxir_pulse import __version__
from ctxir_pulse.reporting import render_report_csv
from ctxir_pulse.server import PulseControlPlane


def _post_json(url: str, payload: dict[str, Any], api_key: str | None = None) -> dict[str, Any]:
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["X-Ctxir-Api-Key"] = api_key
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8") or "{}")


def _get_json(url: str, api_key: str | None = None) -> dict[str, Any]:
    hdrs: dict[str, str] = {}
    if api_key:
        hdrs["X-Ctxir-Api-Key"] = api_key
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8") or "{}")


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg = ctxir.PulseConfig(
        host=args.host,
        port=args.port,
        db_path=args.db,
        webhook_secret=args.webhook_secret or os.environ.get("CTXIR_PULSE_WEBHOOK_SECRET"),
        admin_api_key=args.api_key or os.environ.get("CTXIR_PULSE_API_KEY"),
        cors_allow_origin=args.cors_origin,
        alert_webhook_url=args.alert_webhook_url,
        alert_min_hit_ratio=args.alert_min_hit_ratio,
        alert_max_tenant_cost_usd=args.alert_max_tenant_cost_usd,
        alert_max_latency_ms=args.alert_max_latency_ms,
    )
    srv = PulseControlPlane(cfg)
    print(f"ctxir-pulse {__version__} listening on http://{args.host}:{args.port}/dashboard (db={args.db})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    base = args.url.rstrip("/")
    rep = _get_json(f"{base}/api/report?since_hours={args.since_hours}", api_key=args.api_key)
    t = rep["totals"]
    print(
        f"ctxir-pulse FinOps Report ({rep['window_hours']}h | source={rep['telemetry_source']}): "
        f"requests={t['requests']} | hit={t['reconciled_hit_ratio'] * 100:.1f}% | "
        f"spend=${t['reconciled_cost_usd']:.4f} | saved=${t['reconciled_savings_usd']:.4f} "
        f"({t['effective_discount_pct']}%) | annualized_savings=${t['annualized_savings_usd']:,.2f}"
    )
    for row in rep.get("by_tenant") or []:
        print(
            f"  - {row['tenant']}: reqs={row['requests']} hit={row['reconciled_hit_ratio'] * 100:.1f}% "
            f"spend=${row['reconciled_cost_usd']:.5f} saved=${row['reconciled_savings_usd']:.5f} "
            f"annualized=${row['annualized_savings_usd']:,.2f}"
        )
    if args.csv:
        Path(args.csv).write_text(render_report_csv(rep), encoding="utf-8")
        print(f"Wrote CSV report to {args.csv}")
    return 0


def _cmd_register(args: argparse.Namespace) -> int:
    base = args.url.rstrip("/")
    res = _post_json(
        f"{base}/api/clusters/register",
        {
            "name": args.name,
            "proxy_url": args.proxy_url,
            "region": args.region,
            "policy_file": args.policy_file,
            "api_key": args.proxy_api_key,
        },
        api_key=args.api_key,
    )
    print(f"Registered cluster: {res.get('cluster')}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    cfg = ctxir.PulseConfig(host="127.0.0.1", port=args.port, db_path=":memory:")
    with PulseControlPlane(cfg) as srv:
        port = srv._httpd.server_address[1]  # type: ignore[union-attr]  # noqa: SLF001
        base = f"http://127.0.0.1:{port}"
        now_ns = time.time_ns()
        spans = []
        demo_rows = [
            ("acme-prod", "us-east-1", "deepseek-v4.1-flash:1214-cloud", 12000, 11100, 0.0021, 0.0114),
            ("acme-prod", "us-east-1", "deepseek-v4.1-flash:1214-cloud", 11800, 11050, 0.0020, 0.0112),
            ("growth-agents", "eu-west-1", "gpt-4o", 8500, 7400, 0.0052, 0.0168),
            ("local-ollama-dev", "local", "lfm3:latest", 4200, 3900, 0.0005, 0.0038),
        ]
        for idx, (tenant, cluster, model, pt, ct, cost, sav) in enumerate(demo_rows, start=1):
            spans.append(
                {
                    "traceId": f"{idx:032x}",
                    "spanId": f"{idx:016x}",
                    "name": "ctxir.proxy.request",
                    "startTimeUnixNano": str(now_ns - 450_000_000),
                    "endTimeUnixNano": str(now_ns),
                    "attributes": [
                        {"key": "ctxir.tenant", "value": {"stringValue": tenant}},
                        {"key": "ctxir.cluster", "value": {"stringValue": cluster}},
                        {"key": "gen_ai.request.model", "value": {"stringValue": model}},
                        {"key": "ctxir.input_tokens", "value": {"intValue": str(pt)}},
                        {"key": "ctxir.prefix_hit_ratio", "value": {"doubleValue": ct / pt}},
                        {"key": "ctxir.est_cost_usd", "value": {"doubleValue": cost}},
                        {"key": "ctxir.est_savings_usd", "value": {"doubleValue": sav}},
                        {"key": "ctxir.upstream_prompt_tokens", "value": {"intValue": str(pt)}},
                        {"key": "ctxir.upstream_cached_tokens", "value": {"intValue": str(ct)}},
                        {"key": "ctxir.real_upstream_cost_usd", "value": {"doubleValue": cost}},
                        {"key": "ctxir.real_upstream_savings_usd", "value": {"doubleValue": sav}},
                    ],
                }
            )
        _post_json(
            f"{base}/ingest/otlp",
            {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]},
        )
        srv.register_cluster(name="us-east-1-edge", proxy_url="http://127.0.0.1:8787", region="us-east-1")
        rep = _get_json(f"{base}/api/report?since_hours=24")
        t = rep["totals"]
        print(
            f"ctxir-pulse demo ({base}/dashboard): reqs={t['requests']} | "
            f"reconciled_hit={t['reconciled_hit_ratio'] * 100:.1f}% | "
            f"spend=${t['reconciled_cost_usd']:.4f} | saved=${t['reconciled_savings_usd']:.4f} "
            f"({t['effective_discount_pct']}% discount) | annualized_savings=${t['annualized_savings_usd']:,.2f}"
        )
        if args.keep_alive:
            print(f"Dashboard running at {base}/dashboard (Ctrl+C to stop)...", flush=True)
            try:
                while True:
                    time.sleep(1.0)
            except KeyboardInterrupt:
                pass
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ctxir-pulse",
        description="AI FinOps, multi-cluster KV-cache collector & policy control plane built on ctxir",
    )
    parser.add_argument("--version", action="version", version=f"ctxir-pulse {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_srv = sub.add_parser("serve", help="Run the ctxir-pulse collector & FinOps dashboard")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8790)
    p_srv.add_argument("--db", default="ctxir-pulse.db")
    p_srv.add_argument("--webhook-secret", default=None)
    p_srv.add_argument("--api-key", default=None)
    p_srv.add_argument("--cors-origin", default=None)
    p_srv.add_argument("--alert-webhook-url", default=None)
    p_srv.add_argument("--alert-min-hit-ratio", type=float, default=None)
    p_srv.add_argument("--alert-max-tenant-cost-usd", type=float, default=None)
    p_srv.add_argument("--alert-max-latency-ms", type=float, default=None)

    p_rep = sub.add_parser("report", help="Fetch executive FinOps ROI report from a running ctxir-pulse")
    p_rep.add_argument("--url", default="http://127.0.0.1:8790")
    p_rep.add_argument("--since-hours", type=float, default=24.0)
    p_rep.add_argument("--api-key", default=None)
    p_rep.add_argument("--csv", default=None, help="Optional file path to export CSV")

    p_reg = sub.add_parser("register", help="Register an edge ctxir-proxy cluster with ctxir-pulse")
    p_reg.add_argument("--url", default="http://127.0.0.1:8790")
    p_reg.add_argument("--name", required=True)
    p_reg.add_argument("--proxy-url", required=True)
    p_reg.add_argument("--region", default="default")
    p_reg.add_argument("--policy-file", default=None)
    p_reg.add_argument("--proxy-api-key", default=None)
    p_reg.add_argument("--api-key", default=None)

    p_demo = sub.add_parser("demo", help="Run an instant offline FinOps demo with realistic multi-tenant spans")
    p_demo.add_argument("--port", type=int, default=0)
    p_demo.add_argument("--keep-alive", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "report":
        return _cmd_report(args)
    if args.command == "register":
        return _cmd_register(args)
    if args.command == "demo":
        return _cmd_demo(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
