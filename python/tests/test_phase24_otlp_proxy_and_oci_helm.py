"""Phase 24 (v1.3.0) tests: Native proxy OTLP/JSON span push & OCI Helm publishing."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import ctxir
from ctxir import CtxirProxyServer, ProxyConfig


def test_python_proxy_exports_otlp_json_spans_non_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ctxir.parse_version_tuple(ctxir.__version__) >= (1, 3, 0)

    # Stub upstream LLM endpoint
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

    # Stub local OTLP/JSON collector at /v1/traces
    received_spans: list[dict[str, Any]] = []

    class _OtelHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/v1/traces":
                received_spans.append(body)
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
    otel_url = f"http://{otel_srv.server_address[0]}:{otel_srv.server_address[1]}"

    try:
        monkeypatch.setenv("CTXIR_OTLP_ENDPOINT", otel_url)
        monkeypatch.setenv("CTXIR_OTLP_SERVICE_NAME", "ctxir-py-otel-test")
        cfg = ProxyConfig.from_env(upstream_base_url=up_url, host="127.0.0.1", port=0)
        assert cfg.otlp_endpoint == otel_url
        assert cfg.otlp_service_name == "ctxir-py-otel-test"

        with CtxirProxyServer(cfg) as proxy:
            with urllib.request.urlopen(f"{proxy.base_url}/health", timeout=5) as hr:
                health = json.loads(hr.read().decode("utf-8"))
            assert health["otlp_enabled"] is True

            req = urllib.request.Request(
                f"{proxy.base_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "gpt-4o",
                        "messages": [
                            {
                                "role": "system",
                                "content": "Private system prompt.\nrequest_id: req-py-99",
                            },
                            {"role": "user", "content": "Private user message"},
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.headers.get("X-Ctxir-Auto-Healed") == "true"

            deadline = time.monotonic() + 3.0
            while not received_spans and time.monotonic() < deadline:
                time.sleep(0.02)

            assert len(received_spans) == 1
            raw_doc = json.dumps(received_spans[0])
            assert "ctxir-py-otel-test" in raw_doc
            assert "ctxir.proxy_request" in raw_doc
            assert "gpt-4o" in raw_doc
            assert "Private system prompt" not in raw_doc
            assert "Private user message" not in raw_doc

            with urllib.request.urlopen(f"{proxy.base_url}/metrics/prometheus", timeout=5) as pr:
                prom = pr.read().decode("utf-8")
            assert "ctxir_proxy_otlp_spans_exported_total 1" in prom
            assert "ctxir_proxy_otlp_export_errors_total 0" in prom
    finally:
        up_srv.shutdown()
        up_srv.server_close()
        otel_srv.shutdown()
        otel_srv.server_close()


def test_oci_helm_workflow_and_otlp_chart_wiring() -> None:
    root = Path(__file__).resolve().parents[2]
    ghcr_wf = (root / ".github" / "workflows" / "publish-ghcr.yml").read_text(encoding="utf-8")
    assert "publish_helm_oci" in ghcr_wf
    assert "helm registry login ghcr.io" in ghcr_wf
    assert "helm push" in ghcr_wf
    assert "oci://ghcr.io/" in ghcr_wf

    chart_yaml = (root / "charts" / "ctxir-proxy" / "Chart.yaml").read_text(encoding="utf-8")
    deploy_tpl = (
        root / "charts" / "ctxir-proxy" / "templates" / "deployment.yaml"
    ).read_text(encoding="utf-8")
    assert "org.opencontainers.image.source" in chart_yaml
    assert "CTXIR_OTLP_ENDPOINT" in deploy_tpl
    assert "CTXIR_OTLP_SERVICE_NAME" in deploy_tpl
