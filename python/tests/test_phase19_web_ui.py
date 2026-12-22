"""Phase 19 tests: Zero-dependency built-in Web UI (`/ui`), `/ui/inspect`, & `recent_events`."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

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


def test_web_ui_security_headers_inspect_playground_and_recent_events() -> None:
    major, minor, _ = (int(x) for x in ctxir.__version__.split(".")[:3])
    assert (major, minor) >= (0, 8)

    stub, upstream = _start_stub()
    try:
        cfg = ProxyConfig(
            upstream_base_url=upstream,
            host="127.0.0.1",
            port=0,
            anthropic_cache_ttl="1h",
        )
        with CtxirProxyServer(cfg) as proxy:
            # 1. GET / and GET /ui serve hardened HTML dashboard
            for route in ("/", "/ui"):
                with urllib.request.urlopen(f"{proxy.base_url}{route}", timeout=5) as resp:
                    assert resp.status == 200
                    assert "text/html" in resp.headers.get("Content-Type", "")
                    assert resp.headers.get("X-Frame-Options") == "DENY"
                    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
                    assert "Content-Security-Policy" in resp.headers
                    html = resp.read().decode("utf-8")
                    assert "ctxir proxy" in html
                    assert "/ui/inspect" in html

            # 2. Interactive POST /ui/inspect heals OpenAI & Anthropic without touching metrics
            for path, payload in (
                (
                    "/v1/chat/completions",
                    {
                        "model": "gpt-4o",
                        "messages": [
                            {"role": "system", "content": "Policy.\nrequest_id: req-secret-1"},
                            {"role": "user", "content": "Hello"},
                        ],
                    },
                ),
                (
                    "/v1/messages",
                    {
                        "model": "claude-sonnet-4-5",
                        "max_tokens": 256,
                        "system": "Audit.\n2026-12-22T15:30:00Z",
                        "messages": [{"role": "user", "content": "Check"}],
                    },
                ),
            ):
                req = urllib.request.Request(
                    f"{proxy.base_url}/ui/inspect",
                    data=json.dumps({"path": path, "body": payload}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    assert resp.status == 200
                    data = json.loads(resp.read().decode("utf-8"))
                    assert data["auto_healed"] is True
                    assert len(data["extracted_volatile_lines"]) == 1
                    assert data["stable_prefix_hash"]
                    if path == "/v1/messages":
                        assert (
                            data["extra_upstream_headers"].get("anthropic-beta")
                            == "extended-cache-ttl-2025-04-11"
                        )

            # Inspect playground must NOT pollute live proxy request counters
            with urllib.request.urlopen(f"{proxy.base_url}/metrics", timeout=5) as mresp:
                pre_metrics = json.loads(mresp.read().decode("utf-8"))
            assert pre_metrics["requests_total"] == 0
            assert pre_metrics["recent_events"] == []

            # 3. Live proxied request populates sanitized recent_events without leaking prompt text
            live_req = urllib.request.Request(
                f"{proxy.base_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "gpt-4o",
                        "messages": [
                            {"role": "system", "content": "TOP_SECRET_PROMPT\nrequest_id: req-9"},
                            {"role": "user", "content": "SENSITIVE_USER_TEXT"},
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(live_req, timeout=5) as resp:
                assert resp.status == 200
                resp.read()

            with urllib.request.urlopen(f"{proxy.base_url}/metrics", timeout=5) as mresp:
                raw_metrics = mresp.read().decode("utf-8")
            assert "TOP_SECRET_PROMPT" not in raw_metrics
            assert "SENSITIVE_USER_TEXT" not in raw_metrics
            post_metrics = json.loads(raw_metrics)
            assert len(post_metrics["recent_events"]) == 1
            ev = post_metrics["recent_events"][0]
            assert ev["protocol"] == "openai"
            assert ev["auto_healed"] is True
            assert ev["extracted_count"] == 1
    finally:
        stub.shutdown()
        stub.server_close()
