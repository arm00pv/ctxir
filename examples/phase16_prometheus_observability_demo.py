"""Phase 16 Demo: Prometheus /metrics/prometheus Observability for `ctxir proxy`."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ctxir import CtxirProxyServer, ProxyConfig


def _start_stub() -> tuple[ThreadingHTTPServer, str]:
    class _Stub(BaseHTTPRequestHandler):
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

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    h, p = srv.server_address
    return srv, f"http://{h}:{p}"


def main() -> None:
    print("=== Phase 16: Prometheus /metrics/prometheus Observability Demo ===")
    stub, upstream = _start_stub()
    try:
        with CtxirProxyServer(ProxyConfig(upstream_base_url=upstream, port=0)) as proxy:
            for req_id in ("req-1", "req-2"):
                req = urllib.request.Request(
                    f"{proxy.base_url}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": "gpt-4o",
                            "messages": [
                                {"role": "system", "content": f"Static policy.\nrequest_id: {req_id}"},
                                {"role": "user", "content": "Status"},
                            ],
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    resp.read()

            with urllib.request.urlopen(f"{proxy.base_url}/metrics/prometheus", timeout=5) as mresp:
                print(mresp.read().decode("utf-8"))
    finally:
        stub.shutdown()
        stub.server_close()


if __name__ == "__main__":
    main()
