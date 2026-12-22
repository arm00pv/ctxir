"""Phase 15 tests: Zero-dependency HTTP reverse-proxy sidecar (`ctxir proxy`) & CLI `--tiktoken`."""

from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import ctxir
from ctxir import ContextFrame, CtxirProxyServer, ProxyConfig, TraceRecorder
from ctxir.cli import main as cli_main


def _start_mock_upstream() -> tuple[ThreadingHTTPServer, list[dict[str, Any]], str]:
    recorded: list[dict[str, Any]] = []

    class _UpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            recorded.append({"method": "GET", "path": self.path, "headers": dict(self.headers)})
            if self.path == "/v1/rate_limit_test":
                raw = json.dumps({"error": "rate_limited"}).encode("utf-8")
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return
            raw = json.dumps({"data": [{"id": "gpt-4o"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body_raw = self.rfile.read(length)
            body = json.loads(body_raw.decode("utf-8"))
            recorded.append(
                {
                    "method": "POST",
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
            )
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in (
                    b'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n',
                    b'data: {"choices":[{"delta":{"content":"world"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ):
                    self.wfile.write(chunk)
                    self.wfile.flush()
                return

            raw = json.dumps({"ok": True, "echo_path": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    host, port = srv.server_address
    return srv, recorded, f"http://{host}:{port}"


def _http_json(
    url: str, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None
) -> tuple[int, dict[str, str], dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_hdrs = dict(headers or {})
    if data is not None:
        req_hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(
        url,
        data=data,
        headers=req_hdrs,
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, {k.lower(): v for k, v in resp.headers.items()}, json.loads(raw)


def test_proxy_heals_openai_chat_responses_anthropic_and_sse() -> None:
    major, minor, _ = (int(x) for x in ctxir.__version__.split(".")[:3])
    assert (major, minor) >= (0, 4)

    upstream, recorded, upstream_url = _start_mock_upstream()
    recorder = TraceRecorder()
    try:
        cfg = ProxyConfig(
            upstream_base_url=upstream_url,
            host="127.0.0.1",
            port=0,
            anthropic_cache_ttl="1h",
            trace_recorder=recorder,
        )
        with CtxirProxyServer(cfg) as proxy:
            # 1. Health endpoint
            st, _, health = _http_json(f"{proxy.base_url}/health")
            assert st == 200
            assert health["status"] == "ok"
            assert health["version"] == ctxir.__version__

            # 2. OpenAI /v1/chat/completions auto-heal + canonical tools + preserve extra params
            tools_unsorted = [
                {"type": "function", "function": {"name": "z_tool", "description": "Z", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "a_tool", "description": "A", "parameters": {"type": "object"}}},
            ]
            st1, hdr1, _ = _http_json(
                f"{proxy.base_url}/v1/chat/completions",
                {
                    "model": "gpt-4o",
                    "messages": [
                        {
                            "role": "system",
                            "content": "Static fleet rules.\nrequest_id: req-100\n2026-12-22T14:00:00Z",
                        },
                        {"role": "user", "content": "Check status"},
                    ],
                    "tools": tools_unsorted,
                    "seed": 42,
                    "response_format": {"type": "json_object"},
                },
                headers={"Authorization": "Bearer sk-test"},
            )
            assert st1 == 200
            assert hdr1["x-ctxir-auto-healed"] == "true"
            assert hdr1["x-ctxir-extracted-count"] == "2"

            upstream_req = recorded[-1]["body"]
            assert upstream_req["seed"] == 42
            assert upstream_req["response_format"] == {"type": "json_object"}
            assert [t["function"]["name"] for t in upstream_req["tools"]] == ["a_tool", "z_tool"]
            assert "req-100" not in upstream_req["messages"][0]["content"]
            assert "req-100" in upstream_req["messages"][-1]["content"]
            assert recorded[-1]["headers"]["authorization"] == "Bearer sk-test"

            # Second identical turn with different request_id -> identical stable prefix hash!
            st2, hdr2, _ = _http_json(
                f"{proxy.base_url}/v1/chat/completions",
                {
                    "model": "gpt-4o",
                    "messages": [
                        {
                            "role": "system",
                            "content": "Static fleet rules.\nrequest_id: req-200\n2026-12-22T14:05:00Z",
                        },
                        {"role": "user", "content": "Check status"},
                    ],
                    "tools": list(reversed(tools_unsorted)),
                },
            )
            assert st2 == 200
            assert hdr2["x-ctxir-stable-prefix-hash"] == hdr1["x-ctxir-stable-prefix-hash"]
            assert float(hdr2["x-ctxir-sim-cache-hit"]) > 0.5

            # 3. Streaming SSE passthrough on /v1/chat/completions
            stream_req = urllib.request.Request(
                f"{proxy.base_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "gpt-4o",
                        "stream": True,
                        "messages": [
                            {"role": "system", "content": "Static.\ntrace_id=tr-9"},
                            {"role": "user", "content": "Stream hello"},
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(stream_req, timeout=10) as sresp:
                assert sresp.status == 200
                sse_text = sresp.read().decode("utf-8")
                assert "hello " in sse_text and "world" in sse_text and "[DONE]" in sse_text

            # 4. OpenAI Responses API (/v1/responses)
            st_r, hdr_r, _ = _http_json(
                f"{proxy.base_url}/v1/responses",
                {
                    "model": "gpt-5-mini",
                    "instructions": "Concise policy.\nsession_id=sess-77",
                    "input": "Summarize telemetry",
                    "reasoning": {"effort": "low"},
                },
            )
            assert st_r == 200
            assert hdr_r["x-ctxir-auto-healed"] == "true"
            resp_body = recorded[-1]["body"]
            assert resp_body["reasoning"] == {"effort": "low"}
            assert "sess-77" not in resp_body["instructions"]

            # 5. Anthropic Messages API (/v1/messages) with 1h TTL header injection
            st_a, hdr_a, _ = _http_json(
                f"{proxy.base_url}/v1/messages",
                {
                    "model": "claude-sonnet-4-5",
                    "system": "Audit codebase.\nrequest_id: req-ant-1",
                    "messages": [{"role": "user", "content": "Inspect PR"}],
                    "max_tokens": 512,
                },
                headers={"x-api-key": "sk-ant-demo"},
            )
            assert st_a == 200
            assert hdr_a["x-ctxir-auto-healed"] == "true"
            ant_call = recorded[-1]
            assert ant_call["headers"]["anthropic-beta"] == "extended-cache-ttl-2025-04-11"
            assert any("cache_control" in b for b in ant_call["body"]["system"])

            # 6. Passthrough GET /v1/models and faithful upstream 429 propagation
            st_m, _, models = _http_json(f"{proxy.base_url}/v1/models")
            assert st_m == 200 and models["data"][0]["id"] == "gpt-4o"
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _http_json(f"{proxy.base_url}/v1/rate_limit_test")
            assert exc_info.value.code == 429

            # 7. Live /metrics snapshot & trace recorder events
            st_met, _, metrics = _http_json(f"{proxy.base_url}/metrics")
            assert st_met == 200
            assert metrics["healed_requests"] == 5
            assert metrics["volatile_lines_extracted"] == 7
            assert metrics["passthrough_requests"] == 2
            assert len(recorder.events) == 5
    finally:
        upstream.shutdown()
        upstream.server_close()


def test_proxy_strict_lint_blocks_unhealed_volatile_prefix() -> None:
    upstream, _, upstream_url = _start_mock_upstream()
    try:
        cfg = ProxyConfig(
            upstream_base_url=upstream_url,
            host="127.0.0.1",
            port=0,
            extract_volatile_ephemerals=False,
            strict_lint=True,
        )
        with CtxirProxyServer(cfg) as proxy:
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _http_json(
                    f"{proxy.base_url}/v1/chat/completions",
                    {
                        "model": "gpt-4o",
                        "messages": [
                            {"role": "system", "content": "Now: 2026-12-22T14:30:00Z"},
                            {"role": "user", "content": "Hi"},
                        ],
                    },
                )
            assert exc_info.value.code == 422
    finally:
        upstream.shutdown()
        upstream.server_close()


def test_python_cli_tokens_with_tiktoken_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    vocab_lines = [
        f"{base64.b64encode(tok).decode('ascii')} {rank}"
        for tok, rank in [
            (b"h", 0),
            (b"i", 1),
            (b" ", 2),
            (b"a", 3),
            (b"i", 1),
            (b"hi", 10),
            (b" ai", 11),
        ]
    ]
    vocab_file = tmp_path / "mini.tiktoken"
    vocab_file.write_text("\n".join(vocab_lines), encoding="utf-8")

    frame_file = tmp_path / "frame.json"
    frame = ContextFrame().with_pinned_prefix("sys", "hi ai").with_turn("u1", "user", "hi")
    frame_file.write_text(frame.to_json(), encoding="utf-8")

    rc = cli_main(
        [
            "tokens",
            str(frame_file),
            "--tiktoken",
            str(vocab_file),
            "--per-block-overhead",
            "2",
            "--json",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_tokens"] == 7  # (2 + 2) + (1 + 2)
    assert out["block_tokens"] == [{"block_id": "sys", "tokens": 4}, {"block_id": "u1", "tokens": 3}]
