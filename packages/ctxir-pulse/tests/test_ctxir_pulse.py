"""Comprehensive tests for standalone `ctxir-pulse` built on `ctxir >= 1.18.0`."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import ctxir
import pytest

from ctxir_pulse import PulseControlPlane, build_finops_report, render_report_csv
from ctxir_pulse.cli import main as cli_main


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        hdrs.setdefault("Content-Type", "application/json")
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            raw = resp.read().decode("utf-8")
            ctype = resp.headers.get("Content-Type", "")
            return resp.status, (json.loads(raw) if "json" in ctype else raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, json.loads(raw) if raw.startswith("{") else raw


def test_finops_report_reconciles_real_upstream_and_renders_csv() -> None:
    summary = {
        "totals": {
            "requests": 10,
            "input_tokens": 10000,
            "cached_tokens": 8000,
            "avg_hit_ratio": 0.80,
            "est_cost_usd": 0.05,
            "est_savings_usd": 0.15,
            "real_prompt_tokens": 10000,
            "real_cached_tokens": 9000,
            "real_upstream_hit_ratio": 0.90,
            "real_cost_usd": 0.02,
            "real_savings_usd": 0.18,
        },
        "by_tenant": [
            {
                "tenant": "acme",
                "requests": 10,
                "input_tokens": 10000,
                "cached_tokens": 8000,
                "avg_hit_ratio": 0.80,
                "est_cost_usd": 0.05,
                "est_savings_usd": 0.15,
                "real_prompt_tokens": 10000,
                "real_cached_tokens": 9000,
                "real_upstream_hit_ratio": 0.90,
                "real_cost_usd": 0.02,
                "real_savings_usd": 0.18,
            }
        ],
        "by_cluster": [],
    }
    rep = build_finops_report(summary, since_hours=24.0)
    assert rep["telemetry_source"] == "real_upstream"
    assert rep["totals"]["reconciled_hit_ratio"] == pytest.approx(0.90, abs=1e-4)
    assert rep["totals"]["effective_discount_pct"] == pytest.approx(90.0, abs=1e-2)
    assert rep["totals"]["annualized_savings_usd"] == pytest.approx(0.18 * 365, abs=0.05)

    csv_text = render_report_csv(rep)
    assert "tenant,requests,input_tokens" in csv_text
    assert "acme,10,10000,9000,0.9,0.02,0.18,90.0" in csv_text


def test_pulse_control_plane_otlp_ingest_report_csv_auth_and_dashboard(tmp_path: Path) -> None:
    db_file = str(tmp_path / "pulse.db")
    cfg = ctxir.PulseConfig(host="127.0.0.1", port=0, db_path=db_file, admin_api_key="secret-admin")
    with PulseControlPlane(cfg) as srv:
        port = srv._httpd.server_address[1]  # type: ignore[union-attr]  # noqa: SLF001
        base = f"http://127.0.0.1:{port}"

        # Dashboard loads without auth (admin key stays in-memory in browser)
        code, html = _http_json(f"{base}/dashboard")
        assert code == 200
        assert "ctxir-pulse" in html and "Broadcast Fleet Policy Reload" in html

        # Admin report endpoint enforces API key
        unauth_code, _ = _http_json(f"{base}/api/report")
        assert unauth_code == 401

        # Ingest OTLP span
        now_ns = time.time_ns()
        code, _ = _http_json(
            f"{base}/ingest/otlp",
            method="POST",
            payload={
                "resourceSpans": [
                    {
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "traceId": "0" * 31 + "1",
                                        "spanId": "0" * 15 + "1",
                                        "name": "ctxir.proxy.request",
                                        "startTimeUnixNano": str(now_ns - 200_000_000),
                                        "endTimeUnixNano": str(now_ns),
                                        "attributes": [
                                            {"key": "ctxir.tenant", "value": {"stringValue": "beta-org"}},
                                            {"key": "ctxir.cluster", "value": {"stringValue": "us-west-2"}},
                                            {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o"}},
                                            {"key": "ctxir.input_tokens", "value": {"intValue": "5000"}},
                                            {"key": "ctxir.prefix_hit_ratio", "value": {"doubleValue": 0.9}},
                                            {"key": "ctxir.est_cost_usd", "value": {"doubleValue": 0.01}},
                                            {"key": "ctxir.est_savings_usd", "value": {"doubleValue": 0.04}},
                                        ],
                                    }
                                ]
                            }
                        ]
                    }
                ]
            },
        )
        assert code in (200, 202)

        auth = {"X-Ctxir-Api-Key": "secret-admin"}
        code, rep = _http_json(f"{base}/api/report?since_hours=24", headers=auth)
        assert code == 200
        assert rep["totals"]["requests"] == 1
        assert rep["totals"]["reconciled_savings_usd"] == pytest.approx(0.04, abs=1e-6)
        assert rep["by_tenant"][0]["tenant"] == "beta-org"

        csv_code, csv_body = _http_json(f"{base}/api/report.csv?since_hours=24", headers=auth)
        assert csv_code == 200
        assert "beta-org" in csv_body


def test_pulse_fleet_cluster_registry_live_probe_and_policy_broadcast() -> None:
    reloads: list[str] = []

    class _EdgeProxyStub(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                body = b'{"status":"ok"}'
            elif self.path == "/metrics":
                body = b'{"real_upstream_cache_hit_ratio":0.94,"avg_cache_hit_ratio":0.91}'
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            reloads.append(self.headers.get("X-Ctxir-Api-Key") or "")
            body = b'{"reloaded":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    edge = ThreadingHTTPServer(("127.0.0.1", 0), _EdgeProxyStub)
    edge_url = f"http://127.0.0.1:{edge.server_address[1]}"
    th = threading.Thread(target=edge.serve_forever, daemon=True)
    th.start()
    try:
        with PulseControlPlane(ctxir.PulseConfig(host="127.0.0.1", port=0, db_path=":memory:")) as srv:
            port = srv._httpd.server_address[1]  # type: ignore[union-attr]  # noqa: SLF001
            base = f"http://127.0.0.1:{port}"

            code, reg = _http_json(
                f"{base}/api/clusters/register",
                method="POST",
                payload={"name": "edge-eu", "proxy_url": edge_url, "region": "eu-west-1", "api_key": "edge-secret"},
            )
            assert code == 200 and reg["registered"] is True

            # Verify live probe returns healthy=True & hit_ratio=0.94 and never leaks api_key
            code, cl = _http_json(f"{base}/api/clusters?probe=1")
            assert code == 200
            assert len(cl["clusters"]) == 1
            item = cl["clusters"][0]
            assert item["healthy"] is True
            assert item["hit_ratio"] == pytest.approx(0.94, abs=1e-4)
            assert "api_key" not in item

            # Broadcast policy reload across registered fleet
            code, pushed = _http_json(
                f"{base}/api/clusters/broadcast-policy",
                method="POST",
                payload={"policy": {"default": {"rpm": 60, "daily_budget_usd": 25.0}}},
            )
            assert code == 200 and pushed["pushed"] is True
            assert pushed["results"][0]["ok"] is True
            assert reloads == ["edge-secret"]
    finally:
        edge.shutdown()
        edge.server_close()
        th.join(timeout=3.0)


def test_pulse_cli_demo_runs_cleanly() -> None:
    assert cli_main(["demo"]) == 0
