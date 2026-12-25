"""Phase 54 tests: ctxir doctor Active Prefix Intelligence & spillover check."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ctxir.doctor import run_doctor
from ctxir.proxy import CtxirProxyServer, ProxyConfig


def test_doctor_reports_proxy_active_intelligence_telemetry() -> None:
    class _StubUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps({"models": [{"name": "lfm3:latest"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubUpstream)
    up_url = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with CtxirProxyServer(ProxyConfig(host="127.0.0.1", port=0, upstream_base_url=up_url)) as proxy:
            rep = run_doctor(upstream=up_url, proxy=proxy.base_url, model="lfm3:latest")
            assert rep.healthy is True
            by_name = {c.name: c for c in rep.checks}
            assert "proxy_active_intelligence" in by_name
            assert by_name["proxy_active_intelligence"].status == "pass"
            assert "spillovers=0" in by_name["proxy_active_intelligence"].detail
            assert "avg_ttft=" in by_name["proxy_active_intelligence"].detail
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)
