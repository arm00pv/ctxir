"""Phase 53 tests: local-to-cloud prefix-aware spillover (--fallback-upstream,
--spillover-above-tokens, --fallback-model) across Python & compiled Rust
ctxir-proxy, plus ctxir-pulse per-tenant spend cap and latency anomaly alerts.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from ctxir.proxy import CtxirProxyServer, ProxyConfig
from ctxir.pulse import CtxirPulseServer, PulseConfig


REPO_ROOT = Path(__file__).resolve().parents[2]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_rust_proxy_bin() -> Path | None:
    exe = "ctxir-proxy.exe" if os.name == "nt" else "ctxir-proxy"
    cargo = shutil.which("cargo")
    if cargo:
        build = subprocess.run(
            [cargo, "build", "-p", "ctxir-proxy"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if build.returncode == 0:
            candidate = REPO_ROOT / "target" / "debug" / exe
            if candidate.is_file():
                return candidate
    for profile in ("debug", "release"):
        candidate = REPO_ROOT / "target" / profile / exe
        if candidate.is_file():
            return candidate
    return None


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        raw = resp.read().decode("utf-8")
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return int(resp.status), hdrs, json.loads(raw)


def _http_text(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return int(resp.status), resp.read().decode("utf-8")


class _TierMockUpstream:
    def __init__(self, tier_name: str) -> None:
        self.tier_name = tier_name
        self.fail_status: int | None = None
        self.received: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(n) if n > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    parent.received.append(body)
                    fail = parent.fail_status
                if fail is not None:
                    err = json.dumps({"error": f"{parent.tier_name} overloaded"}).encode("utf-8")
                    self.send_response(fail)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err)
                    return

                resp = json.dumps(
                    {
                        "id": f"chatcmpl-{parent.tier_name}",
                        "object": "chat.completion",
                        "model": body.get("model"),
                        "tier": parent.tier_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": f"ok:{parent.tier_name}"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 4, "total_tokens": 54},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(resp)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


def _exercise_spillover(
    base_url: str,
    primary: _TierMockUpstream,
    fallback: _TierMockUpstream,
) -> None:
    # 1. Small prompt -> stays on primary local tier with original model
    code, hdrs, body = _http_json(
        f"{base_url}/v1/chat/completions",
        method="POST",
        payload={
            "model": "lfm3:latest",
            "messages": [
                {"role": "system", "content": "Short local prompt."},
                {"role": "user", "content": "Ping"},
            ],
        },
    )
    assert code == 200
    assert body["tier"] == "local"
    assert primary.received[-1]["model"] == "lfm3:latest"
    assert hdrs.get("x-ctxir-spillover") is None

    # 2. Large prompt (> 250 tokens) -> spills over directly to fallback with fallback model
    huge_text = "Detailed repository context line for spillover testing.\n" * 45
    code, hdrs, body = _http_json(
        f"{base_url}/v1/chat/completions",
        method="POST",
        payload={
            "model": "lfm3:latest",
            "messages": [
                {"role": "system", "content": huge_text},
                {"role": "user", "content": "Analyze everything."},
            ],
        },
    )
    assert code == 200
    assert body["tier"] == "cloud-fallback"
    assert hdrs.get("x-ctxir-spillover") == "context_overflow"
    assert hdrs.get("x-ctxir-target-replica") == fallback.base_url
    assert fallback.received[-1]["model"] == "deepseek-v4.1-flash:1214-cloud"

    # 3. Primary returns HTTP 503 -> automatic upstream_error spillover to fallback
    primary.fail_status = 503
    code, hdrs, body = _http_json(
        f"{base_url}/v1/chat/completions",
        method="POST",
        payload={
            "model": "lfm3:latest",
            "messages": [
                {"role": "system", "content": "Short prompt during outage."},
                {"role": "user", "content": "Still alive?"},
            ],
        },
    )
    assert code == 200
    assert body["tier"] == "cloud-fallback"
    assert hdrs.get("x-ctxir-spillover") == "upstream_error"
    assert fallback.received[-1]["model"] == "deepseek-v4.1-flash:1214-cloud"

    # 4. Verify metrics & Prometheus
    _, _, metrics = _http_json(f"{base_url}/metrics")
    assert metrics["spillover_requests_total"] == 2
    _, prom = _http_text(f"{base_url}/metrics/prometheus")
    assert "ctxir_proxy_spillover_requests_total 2" in prom


def test_rust_and_python_proxy_parity_context_overflow_and_error_spillover() -> None:
    p_py = _TierMockUpstream("local")
    f_py = _TierMockUpstream("cloud-fallback")
    try:
        cfg = ProxyConfig(
            host="127.0.0.1",
            port=0,
            upstream_base_url=p_py.base_url,
            fallback_upstream=f_py.base_url,
            spillover_above_tokens=250,
            fallback_model="deepseek-v4.1-flash:1214-cloud",
        )
        with CtxirProxyServer(cfg) as py_proxy:
            _exercise_spillover(py_proxy.base_url, p_py, f_py)
    finally:
        p_py.close()
        f_py.close()

    rust_bin = _resolve_rust_proxy_bin()
    if rust_bin is None:
        pytest.skip("ctxir-proxy Rust binary not available")

    p_rs = _TierMockUpstream("local")
    f_rs = _TierMockUpstream("cloud-fallback")
    port = _pick_free_port()
    proc = subprocess.Popen(
        [
            str(rust_bin),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--upstream",
            p_rs.base_url,
            "--fallback-upstream",
            f_rs.base_url,
            "--spillover-above-tokens",
            "250",
            "--fallback-model",
            "deepseek-v4.1-flash:1214-cloud",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 10.0
        while time.time() < deadline:
            try:
                code, _, _ = _http_json(f"{base_url}/health")
                if code == 200:
                    break
            except Exception:
                time.sleep(0.05)
        else:
            raise AssertionError("ctxir-proxy Rust binary failed to become healthy")
        _exercise_spillover(base_url, p_rs, f_rs)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        p_rs.close()
        f_rs.close()


def test_pulse_tenant_spend_cap_and_latency_anomaly_alerts(tmp_path: Path) -> None:
    alerts: list[dict[str, Any]] = []
    lock = threading.Lock()
    both_done = threading.Event()

    class SinkHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            with lock:
                alerts.append(body)
                if len(alerts) >= 2:
                    both_done.set()
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

    sink = ThreadingHTTPServer(("127.0.0.1", 0), SinkHandler)
    sink_url = f"http://127.0.0.1:{sink.server_address[1]}/alerts"
    th = threading.Thread(target=sink.serve_forever, daemon=True)
    th.start()

    try:
        cfg = PulseConfig(
            host="127.0.0.1",
            port=0,
            db_path=str(tmp_path / "pulse_p53.db"),
            alert_webhook_url=sink_url,
            alert_max_tenant_cost_usd=0.05,
            alert_max_latency_ms=500.0,
        )
        with CtxirPulseServer(cfg) as pulse:
            start_ns = 1_700_000_000_000_000_000
            end_ns = start_ns + 1_250_000_000  # 1250ms latency spike!
            otlp = {
                "resourceSpans": [
                    {
                        "resource": {
                            "attributes": [
                                {"key": "service.name", "value": {"stringValue": "ctxir-proxy"}}
                            ]
                        },
                        "scopeSpans": [
                            {
                                "spans": [
                                    {
                                        "traceId": "b" * 32,
                                        "spanId": "2" * 16,
                                        "name": "ctxir.proxy_request",
                                        "startTimeUnixNano": str(start_ns),
                                        "endTimeUnixNano": str(end_ns),
                                        "attributes": [
                                            {"key": "ctxir.tenant", "value": {"stringValue": "beta-team"}},
                                            {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                                            {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o"}},
                                            {"key": "ctxir.sim_cache_hit_ratio", "value": {"doubleValue": 0.9}},
                                            {"key": "ctxir.input_tokens", "value": {"intValue": "5000"}},
                                            {"key": "ctxir.upstream_prompt_tokens", "value": {"intValue": "5000"}},
                                            {"key": "ctxir.upstream_cached_tokens", "value": {"intValue": "4000"}},
                                            {"key": "ctxir.real_upstream_cost_usd", "value": {"doubleValue": 0.082}},
                                            {"key": "ctxir.real_upstream_savings_usd", "value": {"doubleValue": 0.02}},
                                        ],
                                    }
                                ]
                            }
                        ],
                    }
                ]
            }
            code, _, resp = _http_json(
                f"{pulse.base_url}/ingest/otlp",
                method="POST",
                payload=otlp,
            )
            assert code == 202
            assert resp["spans_ingested"] == 1
            assert both_done.wait(timeout=4.0), f"expected 2 alerts, got {alerts}"

            by_event = {a["event"]: a for a in alerts}
            assert "tenant_spend_exceeded" in by_event
            assert by_event["tenant_spend_exceeded"]["severity"] == "critical"
            assert by_event["tenant_spend_exceeded"]["details"]["tenant"] == "beta-team"
            assert abs(by_event["tenant_spend_exceeded"]["details"]["cost_usd"] - 0.082) < 1e-6

            assert "latency_anomaly" in by_event
            assert by_event["latency_anomaly"]["severity"] == "warning"
            assert by_event["latency_anomaly"]["details"]["tenant"] == "beta-team"
            assert abs(by_event["latency_anomaly"]["details"]["latency_ms"] - 1250.0) < 0.5
    finally:
        sink.shutdown()
        sink.server_close()
        th.join(timeout=3.0)
