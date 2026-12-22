"""Phase 15 Demo: Language-Agnostic HTTP Reverse-Proxy Sidecar (`ctxir proxy`).

Any language (Node, Go, Java, Rust, Python, curl) can point its `OPENAI_BASE_URL` or
`ANTHROPIC_BASE_URL` at `http://127.0.0.1:8787` to get automatic prefix-cache healing,
canonical tool sorting, and live `/metrics`.

Run offline (default, loopback stub) or against native Windows Ollama (`--live-ollama`):
    python examples/phase15_proxy_sidecar_demo.py
    python examples/phase15_proxy_sidecar_demo.py --live-ollama
"""

from __future__ import annotations

import argparse
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ctxir import CtxirProxyServer, ProxyConfig


def _start_stub_upstream() -> tuple[ThreadingHTTPServer, str]:
    class _Stub(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            resp = {
                "id": "chatcmpl-demo",
                "model": body.get("model", "demo"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"ok (system_len={len(body['messages'][0]['content'])}, msgs={len(body['messages'])})",
                        },
                    }
                ],
            }
            raw = json.dumps(resp).encode("utf-8")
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


def _post_chat(base_url: str, model: str, req_id: str, prompt: str) -> tuple[dict[str, str], dict[str, Any]]:
    payload = {
        "model": model,
        "max_tokens": 32,
        "temperature": 0.0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a deterministic fleet operations assistant.\n"
                    f"request_id: {req_id}\n"
                    "Always reply concisely."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return {k.lower(): v for k, v in resp.headers.items()}, json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-ollama", action="store_true")
    parser.add_argument("--model", default="lfm3-omni:latest")
    args = parser.parse_args()

    stub: ThreadingHTTPServer | None = None
    if args.live_ollama:
        upstream = "http://127.0.0.1:11434"
        model = args.model
    else:
        stub, upstream = _start_stub_upstream()
        model = "gpt-4o-stub"

    try:
        print(f"=== Phase 15: ctxir proxy Reverse-Proxy Demo (upstream={upstream}) ===")
        with CtxirProxyServer(ProxyConfig(upstream_base_url=upstream, port=0)) as proxy:
            h1, r1 = _post_chat(proxy.base_url, model, "req-001", "Reply with OK.")
            h2, r2 = _post_chat(proxy.base_url, model, "req-002", "Reply with OK.")
            print(
                f"Turn 1: auto_healed={h1.get('x-ctxir-auto-healed')} "
                f"prefix={h1.get('x-ctxir-stable-prefix-hash', '')[:12]} "
                f"sim_hit={h1.get('x-ctxir-sim-cache-hit')} "
                f"reply={r1['choices'][0]['message']['content']!r}"
            )
            print(
                f"Turn 2: auto_healed={h2.get('x-ctxir-auto-healed')} "
                f"prefix={h2.get('x-ctxir-stable-prefix-hash', '')[:12]} "
                f"sim_hit={h2.get('x-ctxir-sim-cache-hit')} "
                f"reply={r2['choices'][0]['message']['content']!r}"
            )
            with urllib.request.urlopen(f"{proxy.base_url}/metrics", timeout=5) as mresp:
                metrics = json.loads(mresp.read().decode("utf-8"))
            print(f"Proxy /metrics: {json.dumps(metrics)}")
    finally:
        if stub is not None:
            stub.shutdown()
            stub.server_close()


if __name__ == "__main__":
    main()
