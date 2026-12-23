"""Phase 25 (v1.4.0) tests: SaaS OTLP auth headers & per-tenant token-bucket rate limiting."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import ctxir
from ctxir import CtxirProxyServer, ProxyConfig, parse_otlp_headers


def test_python_proxy_otlp_auth_headers_and_per_tenant_rate_limiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ctxir.parse_version_tuple(ctxir.__version__) >= (1, 4, 0)

    parsed = parse_otlp_headers("Authorization=Bearer tok-abc==, X-Honeycomb-Team=hc-42")
    assert parsed == {"Authorization": "Bearer tok-abc==", "X-Honeycomb-Team": "hc-42"}

    class _UpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            raw = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    captured_otel_headers: list[dict[str, str]] = []

    class _OtelHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            captured_otel_headers.append({k.lower(): v for k, v in self.headers.items()})
            raw = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    otel_srv = ThreadingHTTPServer(("127.0.0.1", 0), _OtelHandler)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    threading.Thread(target=otel_srv.serve_forever, daemon=True).start()
    up_url = f"http://{up_srv.server_address[0]}:{up_srv.server_address[1]}"
    otel_url = f"http://{otel_srv.server_address[0]}:{otel_srv.server_address[1]}/v1/traces"

    try:
        monkeypatch.setenv("CTXIR_OTLP_ENDPOINT", otel_url)
        monkeypatch.setenv(
            "CTXIR_OTLP_HEADERS", "Authorization=Bearer secret-py-tok==, X-Datadog-Key=dd-9"
        )
        monkeypatch.setenv("CTXIR_RATE_LIMIT_RPM", "60")
        monkeypatch.setenv("CTXIR_RATE_LIMIT_BURST", "2")
        cfg = ProxyConfig.from_env(upstream_base_url=up_url, host="127.0.0.1", port=0)
        assert cfg.rate_limit_rpm == 60
        assert cfg.rate_limit_burst == 2
        assert cfg.otlp_headers["Authorization"] == "Bearer secret-py-tok=="

        with CtxirProxyServer(cfg) as proxy:
            # /health exposes rate_limit_rpm and NEVER leaks OTLP auth headers
            with urllib.request.urlopen(f"{proxy.base_url}/health", timeout=5) as hr:
                health_txt = hr.read().decode("utf-8")
            assert "secret-py-tok" not in health_txt
            assert json.loads(health_txt)["rate_limit_rpm"] == 60

            payload = json.dumps(
                {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]}
            ).encode("utf-8")

            def _post(tenant: str) -> tuple[int, dict[str, str]]:
                req = urllib.request.Request(
                    f"{proxy.base_url}/v1/chat/completions",
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "X-Ctxir-Tenant": tenant,
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as r:
                        return int(r.status), {k.lower(): v for k, v in r.headers.items()}
                except urllib.error.HTTPError as exc:
                    return int(exc.code), {k.lower(): v for k, v in exc.headers.items()}

            s1, h1 = _post("tenant-a")
            assert s1 == 200
            assert h1["x-ratelimit-limit"] == "60"
            assert h1["x-ratelimit-remaining"] == "1"

            s2, h2 = _post("tenant-a")
            assert s2 == 200
            assert h2["x-ratelimit-remaining"] == "0"

            # 3rd burst request for tenant-a triggers HTTP 429 Too Many Requests
            s3, h3 = _post("tenant-a")
            assert s3 == 429
            assert int(h3["retry-after"]) >= 1
            assert h3["x-ratelimit-remaining"] == "0"

            # tenant-b has an independent bucket -> allowed!
            sb, _ = _post("tenant-b")
            assert sb == 200

            # Wait for background OTLP push and verify SaaS auth headers arrived
            deadline = time.monotonic() + 3.0
            while not captured_otel_headers and time.monotonic() < deadline:
                time.sleep(0.02)
            assert captured_otel_headers
            assert captured_otel_headers[0].get("authorization") == "Bearer secret-py-tok=="
            assert captured_otel_headers[0].get("x-datadog-key") == "dd-9"

            # Prometheus tracks rate-limited rejections and never leaks auth tokens
            with urllib.request.urlopen(f"{proxy.base_url}/metrics/prometheus", timeout=5) as pr:
                prom = pr.read().decode("utf-8")
            assert "ctxir_proxy_rate_limited_requests_total 1" in prom
            assert "secret-py-tok" not in prom
    finally:
        up_srv.shutdown()
        up_srv.server_close()
        otel_srv.shutdown()
        otel_srv.server_close()


def test_helm_chart_wires_secret_otlp_headers_and_rate_limit() -> None:
    root = Path(__file__).resolve().parents[2]
    deploy_tpl = (
        root / "charts" / "ctxir-proxy" / "templates" / "deployment.yaml"
    ).read_text(encoding="utf-8")
    values = (root / "charts" / "ctxir-proxy" / "values.yaml").read_text(encoding="utf-8")
    assert "CTXIR_OTLP_HEADERS" in deploy_tpl
    assert "secretKeyRef" in deploy_tpl
    assert "CTXIR_RATE_LIMIT_RPM" in deploy_tpl
    assert "CTXIR_RATE_LIMIT_BURST" in deploy_tpl
    assert "otlpHeadersSecret:" in values
    assert "rateLimitRpm:" in values
