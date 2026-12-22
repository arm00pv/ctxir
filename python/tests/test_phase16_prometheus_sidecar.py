"""Phase 16 tests: Prometheus /metrics/prometheus exposition, env config, and sidecar packaging."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import ctxir
from ctxir import CtxirProxyServer, ProxyConfig


def _start_stub() -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            raw = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    h, p = srv.server_address
    return srv, f"http://{h}:{p}"


def _post_json(url: str, body: dict[str, Any]) -> None:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200
        resp.read()


def test_prometheus_metrics_endpoint_and_protocol_labels() -> None:
    major, minor, _ = (int(x) for x in ctxir.__version__.split(".")[:3])
    assert (major, minor) >= (0, 5)

    stub, upstream_url = _start_stub()
    try:
        cfg = ProxyConfig(upstream_base_url=upstream_url, host="127.0.0.1", port=0)
        with CtxirProxyServer(cfg) as proxy:
            _post_json(
                f"{proxy.base_url}/v1/chat/completions",
                {
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "system", "content": "Policy.\nrequest_id: req-1"},
                        {"role": "user", "content": "Hello"},
                    ],
                },
            )
            _post_json(
                f"{proxy.base_url}/v1/responses",
                {
                    "model": "gpt-5-mini",
                    "instructions": "Policy.\nsession_id=s-1",
                    "input": "Hi",
                },
            )
            _post_json(
                f"{proxy.base_url}/v1/messages",
                {
                    "model": "claude-sonnet-4-5",
                    "system": "Policy.\n2026-12-22T14:50:00Z",
                    "messages": [{"role": "user", "content": "Review"}],
                    "max_tokens": 128,
                },
            )

            with urllib.request.urlopen(
                f"{proxy.base_url}/metrics/prometheus", timeout=10
            ) as resp:
                assert resp.status == 200
                ct = resp.headers.get("Content-Type", "")
                assert "text/plain" in ct and "0.0.4" in ct
                text = resp.read().decode("utf-8")

            assert "# TYPE ctxir_proxy_requests_total counter" in text
            assert "ctxir_proxy_requests_total 3" in text
            assert "ctxir_proxy_healed_requests_total 3" in text
            assert "ctxir_proxy_volatile_lines_extracted_total 3" in text
            assert 'ctxir_proxy_requests_by_protocol_total{protocol="openai"} 1' in text
            assert 'ctxir_proxy_requests_by_protocol_total{protocol="openai_responses"} 1' in text
            assert 'ctxir_proxy_requests_by_protocol_total{protocol="anthropic"} 1' in text
            assert "# TYPE ctxir_proxy_avg_simulated_cache_hit_ratio gauge" in text
    finally:
        stub.shutdown()
        stub.server_close()


def test_proxy_config_from_env_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CTXIR_HOST", "0.0.0.0")
    monkeypatch.setenv("CTXIR_PORT", "9090")
    monkeypatch.setenv("CTXIR_UPSTREAM", "https://api.openai.com")
    monkeypatch.setenv("CTXIR_ANTHROPIC_TTL", "1h")
    monkeypatch.setenv("CTXIR_STRICT_LINT", "true")

    cfg = ProxyConfig.from_env()
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 9090
    assert cfg.upstream_base_url == "https://api.openai.com"
    assert cfg.anthropic_cache_ttl == "1h"
    assert cfg.strict_lint is True

    overridden = ProxyConfig.from_env(port=8787, host="127.0.0.1")
    assert overridden.port == 8787
    assert overridden.host == "127.0.0.1"
    assert overridden.upstream_base_url == "https://api.openai.com"


def test_dockerfile_and_compose_sidecar_hardening() -> None:
    root = Path(__file__).resolve().parents[2]
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    compose = (root / "deploy" / "docker-compose.yml").read_text(encoding="utf-8")

    assert "FROM python:3.12-slim AS builder" in dockerfile
    assert "USER ctxir" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "EXPOSE 8787" in dockerfile
    assert 'ENTRYPOINT ["ctxir", "proxy"]' in dockerfile

    assert "/metrics/prometheus" in compose
    assert "CTXIR_UPSTREAM" in compose
