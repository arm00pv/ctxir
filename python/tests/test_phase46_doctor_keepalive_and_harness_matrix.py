"""Phase 46: ctxir doctor CLI, HTTP/1.1 Keep-Alive Reuse, Sanitized --debug-requests, & 5-Harness Matrix."""

from __future__ import annotations

import http.client
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import redirect_stderr
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from ctxir import CtxirProxyServer, ProxyConfig, run_doctor

REPO_ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_rust_proxy_bin() -> Path | None:
    exe = "ctxir-proxy.exe" if os.name == "nt" else "ctxir-proxy"
    if shutil.which("cargo"):
        proc = subprocess.run(
            ["cargo", "build", "-p", "ctxir-proxy"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            built = REPO_ROOT / "target" / "debug" / exe
            if built.is_file():
                return built
    for cand in (REPO_ROOT / "target" / "debug" / exe, REPO_ROOT / "target" / "release" / exe):
        if cand.is_file():
            return cand
    return None


def _http_call(
    method: str,
    url: str,
    *,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    data = json.dumps(body).encode("utf-8") if body is not None else None
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def _wait_ready(url: str, proc: subprocess.Popen[bytes]) -> None:
    for _ in range(80):
        if proc.poll() is not None:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            pytest.fail(f"Rust ctxir-proxy exited prematurely ({proc.returncode}): {err}")
        try:
            st, _, _ = _http_call("GET", f"{url}/health")
            if st == 200:
                return
        except Exception:
            time.sleep(0.05)
    pytest.fail("Rust ctxir-proxy failed to become ready on /health")


def _start_matrix_upstream() -> tuple[ThreadingHTTPServer, str, list[tuple[str, dict[str, Any]]], threading.Lock]:
    captured: list[tuple[str, dict[str, Any]]] = []
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/api/tags":
                body = json.dumps({"models": [{"name": "lfm3-omni:32k"}, {"name": "qwen3.5:4b-32k"}]}).encode("utf-8")
            elif self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "gpt-4o-mini"}]}).encode("utf-8")
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            with lock:
                captured.append((self.path, parsed))

            if self.path == "/api/show":
                body = json.dumps({"modelfile": "FROM lfm3-omni", "details": {"family": "lfm"}}).encode("utf-8")
            elif self.path == "/api/chat":
                ndjson = b'{"model":"lfm3-omni:32k","message":{"role":"assistant","content":"ok"},"done":true}\n'
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(ndjson)))
                self.end_headers()
                self.wfile.write(ndjson)
                return
            elif self.path == "/v1/messages":
                body = json.dumps(
                    {"id": "msg_1", "type": "message", "role": "assistant", "content": [{"type": "text", "text": "ok"}]}
                ).encode("utf-8")
            elif self.path == "/v1/responses":
                body = json.dumps(
                    {"id": "resp_1", "object": "response", "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}
                ).encode("utf-8")
            else:
                body = json.dumps(
                    {
                        "id": "cmpl-46",
                        "object": "chat.completion",
                        "model": parsed.get("model", "gpt-4o-mini"),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    }
                ).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", captured, lock


# ---------------------------------------------------------------------------
# 1. `ctxir doctor` API & CLI Preflight Diagnostics
# ---------------------------------------------------------------------------


def test_ctxir_doctor_healthy_localhost_warning_and_unreachable_failure() -> None:
    up_srv, up_url, _, _ = _start_matrix_upstream()
    try:
        with CtxirProxyServer(
            ProxyConfig(upstream_base_url=up_url, host="127.0.0.1", port=0, proxy_api_key="doc-key")
        ) as proxy:
            rep = run_doctor(
                upstream=up_url,
                proxy=proxy.base_url,
                api_key="doc-key",
                model="lfm3-omni:32k",
            )
            assert rep.healthy is True
            assert "lfm3-omni:32k" in rep.discovered_models
            by_name = {c.name: c for c in rep.checks}
            assert by_name["upstream_reachability"].status == "pass"
            assert by_name["target_model"].status == "pass"
            assert by_name["proxy_health"].status == "pass"
            assert by_name["proxy_inspect_heal"].status == "pass"
            assert by_name["harness_lossless_heal"].status == "pass"
            assert rep.harness_env["OPENAI_BASE_URL"] == f"{proxy.base_url}/v1"
            assert rep.harness_env["OLLAMA_HOST"] == proxy.base_url

            # CLI --json exit 0 on healthy stack
            proc_ok = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ctxir",
                    "doctor",
                    "--upstream",
                    up_url,
                    "--proxy",
                    proxy.base_url,
                    "--api-key",
                    "doc-key",
                    "--model",
                    "lfm3-omni:32k",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc_ok.returncode == 0, proc_ok.stderr
            parsed_ok = json.loads(proc_ok.stdout)
            assert parsed_ok["healthy"] is True

        # Localhost warning + unreachable port -> exit 1
        dead_port = _free_port()
        proc_fail = subprocess.run(
            [
                sys.executable,
                "-m",
                "ctxir",
                "doctor",
                "--upstream",
                f"http://localhost:{dead_port}",
                "--timeout",
                "1.0",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_fail.returncode == 1
        parsed_fail = json.loads(proc_fail.stdout)
        assert parsed_fail["healthy"] is False
        chk_map = {c["name"]: c for c in parsed_fail["checks"]}
        assert chk_map["network_host"]["status"] == "warn"
        assert chk_map["upstream_reachability"]["status"] == "fail"
    finally:
        up_srv.shutdown()
        up_srv.server_close()


# ---------------------------------------------------------------------------
# 2. HTTP/1.1 Keep-Alive Reuse + Sanitized --debug-requests on Rust & Python Proxies
# ---------------------------------------------------------------------------


def test_rust_proxy_http11_keepalive_reuse_and_sanitized_debug_requests() -> None:
    rust_bin = _resolve_rust_proxy_bin()
    if rust_bin is None:
        pytest.skip("compiled ctxir-proxy binary and cargo not available")

    up_srv, up_url, _, _ = _start_matrix_upstream()
    secret_key = "secret-debug-key-46"
    pii_marker = "TOP-SECRET-PII-46-SSN-000"

    try:
        rs_port = _free_port()
        rs_url = f"http://127.0.0.1:{rs_port}"
        rs_proc = subprocess.Popen(
            [
                str(rust_bin),
                "--host",
                "127.0.0.1",
                "--port",
                str(rs_port),
                "--upstream",
                up_url,
                "--proxy-api-key",
                secret_key,
                "--debug-requests",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_ready(rs_url, rs_proc)

            # Reuse ONE persistent TCP socket across 5 consecutive HTTP/1.1 requests!
            conn = http.client.HTTPConnection("127.0.0.1", rs_port, timeout=10)
            try:
                conn.request("GET", "/health")
                r1 = conn.getresponse()
                assert r1.status == 200
                r1.read()
                assert r1.getheader("Connection", "").lower() == "keep-alive"
                first_local_addr = conn.sock.getsockname()

                conn.request("GET", "/metrics")
                r2 = conn.getresponse()
                assert r2.status == 200
                r2.read()
                assert conn.sock.getsockname() == first_local_addr

                for idx in range(3):
                    payload = json.dumps(
                        {
                            "model": "gpt-4o-mini",
                            "messages": [
                                {"role": "system", "content": f"Keep-alive prompt.\nRequest ID: ka-{idx}"},
                                {"role": "user", "content": f"Turn {idx} containing {pii_marker}"},
                            ],
                        }
                    )
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=payload,
                        headers={
                            "Content-Type": "application/json",
                            "X-Ctxir-Api-Key": secret_key,
                        },
                    )
                    rk = conn.getresponse()
                    assert rk.status == 200
                    rk.read()
                    assert rk.getheader("Connection", "").lower() == "keep-alive"
                    assert conn.sock.getsockname() == first_local_addr

                # Explicit Connection: close closes cleanly
                conn.request("GET", "/health", headers={"Connection": "close"})
                r_close = conn.getresponse()
                assert r_close.status == 200
                assert r_close.getheader("Connection", "").lower() == "close"
                r_close.read()
            finally:
                conn.close()
        finally:
            rs_proc.terminate()
            try:
                _, rs_stderr = rs_proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                rs_proc.kill()
                _, rs_stderr = rs_proc.communicate(timeout=5)

        rs_err_text = rs_stderr.decode("utf-8", errors="replace")
        assert "[ctxir-debug] POST /v1/chat/completions proto=openai status=200" in rs_err_text
        assert "healed=true volatile=1" in rs_err_text
        assert pii_marker not in rs_err_text
        assert secret_key not in rs_err_text

        # Verify Python CtxirProxyServer --debug-requests emits matching sanitized line
        py_err_buf = io.StringIO()
        with redirect_stderr(py_err_buf):
            with CtxirProxyServer(
                ProxyConfig(
                    upstream_base_url=up_url,
                    host="127.0.0.1",
                    port=0,
                    proxy_api_key=secret_key,
                    debug_requests=True,
                )
            ) as py_proxy:
                st, _, _ = _http_call(
                    "POST",
                    f"{py_proxy.base_url}/v1/chat/completions",
                    headers={"X-Ctxir-Api-Key": secret_key},
                    body={
                        "model": "gpt-4o-mini",
                        "messages": [
                            {"role": "system", "content": "Py debug prompt.\nRequest ID: py-dbg-1"},
                            {"role": "user", "content": pii_marker},
                        ],
                    },
                )
                assert st == 200
                time.sleep(0.05)
        py_err_text = py_err_buf.getvalue()
        assert "[ctxir-debug] POST /v1/chat/completions proto=openai status=200" in py_err_text
        assert "healed=true volatile=1" in py_err_text
        assert pii_marker not in py_err_text
        assert secret_key not in py_err_text
    finally:
        up_srv.shutdown()
        up_srv.server_close()


# ---------------------------------------------------------------------------
# 3. 5-Harness Protocol Compatibility Matrix (Rust Binary & Python Proxy Parity)
# ---------------------------------------------------------------------------


def test_five_harness_protocol_compatibility_matrix_rust_and_python() -> None:
    rust_bin = _resolve_rust_proxy_bin()
    if rust_bin is None:
        pytest.skip("compiled ctxir-proxy binary and cargo not available")

    up_srv, up_url, captured, cap_lock = _start_matrix_upstream()
    try:
        rs_port = _free_port()
        rs_url = f"http://127.0.0.1:{rs_port}"
        rs_proc = subprocess.Popen(
            [str(rust_bin), "--host", "127.0.0.1", "--port", str(rs_port), "--upstream", up_url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_ready(rs_url, rs_proc)
            with CtxirProxyServer(
                ProxyConfig(upstream_base_url=up_url, host="127.0.0.1", port=0)
            ) as py_proxy:
                for label, base in (("rust", rs_url), ("python", py_proxy.base_url)):
                    with cap_lock:
                        captured.clear()

                    # Harness 1: dsh / Go net/http + Ollama (/api/show passthrough + /api/chat)
                    st_show, _, raw_show = _http_call("POST", f"{base}/api/show", body={"name": "lfm3-omni:32k"})
                    assert st_show == 200 and b"lfm3-omni" in raw_show, label

                    # Harness 2: Cline / Roo / OpenAI SDK (developer role + stream_options + tool_choice + multimodal image_url)
                    cline_body = {
                        "model": "gpt-4o-mini",
                        "stream_options": {"include_usage": True},
                        "tool_choice": "auto",
                        "messages": [
                            {"role": "developer", "content": "Cline rules.\nSession ID: cline-42"},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "Inspect screenshot"},
                                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                                ],
                            },
                        ],
                    }
                    st_c, _, _ = _http_call("POST", f"{base}/v1/chat/completions", body=cline_body)
                    assert st_c == 200, label
                    with cap_lock:
                        _, sent_c = captured[-1]
                    assert sent_c["stream_options"] == {"include_usage": True}, label
                    assert sent_c["tool_choice"] == "auto", label
                    assert sent_c["messages"][0]["content"] == "Cline rules.", label
                    assert sent_c["messages"][1]["content"][1]["type"] == "image_url", label

                    # Harness 3: Claude Code / Anthropic SDK (array system + thinking + tool_use/tool_result)
                    claude_body = {
                        "model": "claude-sonnet-4-5",
                        "max_tokens": 1024,
                        "thinking": {"type": "enabled", "budget_tokens": 1024},
                        "system": [{"type": "text", "text": "Claude Code rules.\nTrace ID: cc-99"}],
                        "messages": [
                            {"role": "user", "content": [{"type": "text", "text": "Edit file"}]},
                            {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_9", "name": "edit", "input": {"f": "a.py"}}]},
                            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_9", "content": "done"}]},
                        ],
                    }
                    st_cl, _, _ = _http_call("POST", f"{base}/v1/messages", body=claude_body)
                    assert st_cl == 200, label
                    with cap_lock:
                        _, sent_cl = captured[-1]
                    assert sent_cl["thinking"] == {"type": "enabled", "budget_tokens": 1024}, label
                    assert sent_cl["messages"][1]["content"][0]["type"] == "tool_use", label
                    assert sent_cl["messages"][2]["content"][0]["type"] == "tool_result", label

                    # Harness 4: Aider / vLLM / OpenRouter (vendor-specific parameters preserved verbatim)
                    aider_body = {
                        "model": "deepseek/deepseek-v4",
                        "top_k": 40,
                        "repetition_penalty": 1.05,
                        "provider": {"order": ["DeepSeek", "Together"]},
                        "messages": [
                            {"role": "system", "content": "Aider git diff rules.\nRequest ID: aid-1"},
                            {"role": "user", "content": "Fix bug"},
                        ],
                    }
                    st_a, _, _ = _http_call("POST", f"{base}/v1/chat/completions", body=aider_body)
                    assert st_a == 200, label
                    with cap_lock:
                        _, sent_a = captured[-1]
                    assert sent_a["top_k"] == 40 and sent_a["repetition_penalty"] == 1.05, label
                    assert sent_a["provider"] == {"order": ["DeepSeek", "Together"]}, label

                    # Harness 5: Codex CLI / OpenAI Responses API (/v1/responses + function_call_output)
                    codex_body = {
                        "model": "gpt-4o",
                        "instructions": "Codex rules.\nRequest ID: codex-7",
                        "input": [
                            {"role": "user", "content": "Run tests"},
                            {"type": "function_call_output", "call_id": "fc_1", "output": "all green"},
                        ],
                    }
                    st_r, _, _ = _http_call("POST", f"{base}/v1/responses", body=codex_body)
                    assert st_r == 200, label
                    with cap_lock:
                        path_r, sent_r = captured[-1]
                    assert path_r == "/v1/responses"
                    assert "Codex rules." in str(sent_r.get("instructions", "")), label
        finally:
            rs_proc.terminate()
            try:
                rs_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                rs_proc.kill()
    finally:
        up_srv.shutdown()
        up_srv.server_close()


# ---------------------------------------------------------------------------
# 4. OpenAPI Version Parity (Incl. Wheel Fallback) & Real Upstream-Reported Cache Metrics
# ---------------------------------------------------------------------------


def test_openapi_version_sync_and_real_upstream_cache_metrics_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `/openapi.json` info.version always matches live `ctxir.__version__` (even in installed
    wheels without repo files) and both Rust & Python proxies track real upstream-reported token &
    KV-cache hits separately from `avg_simulated_cache_hit_ratio`."""
    import ctxir
    import ctxir.openapi as openapi_mod

    rust_bin = _resolve_rust_proxy_bin()
    if rust_bin is None:
        pytest.skip("compiled ctxir-proxy binary and cargo not available")

    # Prove PyPI wheel fallback never returns stale "1.6.0"
    monkeypatch.setattr(openapi_mod, "_SPEC_SOURCE_PATH", Path("/nonexistent/openapi.json"))
    monkeypatch.setattr(openapi_mod, "_DOCS_SPEC_PATH", Path("/nonexistent/docs-openapi.json"))
    fallback_spec = json.loads(openapi_mod.get_openapi_json())
    assert fallback_spec["info"]["version"] == ctxir.__version__
    assert "/api/chat" in fallback_spec["paths"]
    assert "/admin/tenants" in fallback_spec["paths"]

    class _RealUsageUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length) if length > 0 else b"{}"
            if self.path == "/v1/chat/completions":
                body = json.dumps(
                    {
                        "id": "cmpl-real",
                        "object": "chat.completion",
                        "model": "deepseek-v4.1-flash:1214-cloud",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 1000,
                            "completion_tokens": 10,
                            "prompt_tokens_details": {"cached_tokens": 900},
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/v1/messages":
                body = json.dumps(
                    {
                        "id": "msg-real",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "ok"}],
                        "usage": {
                            "input_tokens": 100,
                            "cache_read_input_tokens": 900,
                            "cache_creation_input_tokens": 0,
                            "output_tokens": 8,
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/chat":
                ndjson = (
                    b'{"model":"lfm3-omni:32k","message":{"role":"assistant","content":"hi"},"done":false}\n'
                    b'{"model":"lfm3-omni:32k","message":{"role":"assistant","content":""},"done":true,"prompt_eval_count":420,"eval_count":12}\n'
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(ndjson)))
                self.end_headers()
                self.wfile.write(ndjson)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _RealUsageUpstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    up_url = f"http://127.0.0.1:{up.server_address[1]}"

    try:
        rs_port = _free_port()
        rs_url = f"http://127.0.0.1:{rs_port}"
        rs_proc = subprocess.Popen(
            [str(rust_bin), "--host", "127.0.0.1", "--port", str(rs_port), "--upstream", up_url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_ready(rs_url, rs_proc)
            with CtxirProxyServer(
                ProxyConfig(upstream_base_url=up_url, host="127.0.0.1", port=0)
            ) as py_proxy:
                for label, base in (("rust", rs_url), ("python", py_proxy.base_url)):
                    # 1. /openapi.json version matches live package version
                    st_oa, _, raw_oa = _http_call("GET", f"{base}/openapi.json")
                    assert st_oa == 200, label
                    assert json.loads(raw_oa)["info"]["version"] == ctxir.__version__, label

                    # 2. Before any upstream usage, real_upstream_cache_hit_ratio is null (None)
                    _, _, m0_raw = _http_call("GET", f"{base}/metrics")
                    m0 = json.loads(m0_raw)
                    assert m0["real_upstream_cache_hit_ratio"] is None, label

                    # 3. OpenAI Chat (900/1000 cached) + Anthropic (900/1000 cached) + Ollama NDJSON (420 prompt_eval_count)
                    assert _http_call(
                        "POST",
                        f"{base}/v1/chat/completions",
                        body={"model": "deepseek-v4.1-flash:1214-cloud", "messages": [{"role": "user", "content": "hi"}]},
                    )[0] == 200
                    assert _http_call(
                        "POST",
                        f"{base}/v1/messages",
                        body={"model": "claude-sonnet-4-5", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]},
                    )[0] == 200
                    assert _http_call(
                        "POST",
                        f"{base}/api/chat",
                        body={"model": "lfm3-omni:32k", "messages": [{"role": "user", "content": "hi"}]},
                    )[0] == 200

                    _, _, m1_raw = _http_call("GET", f"{base}/metrics")
                    m1 = json.loads(m1_raw)
                    assert m1["upstream_usage_responses"] == 3, f"{label}: {m1}"
                    assert m1["upstream_prompt_tokens_total"] == 2420, f"{label}: {m1}"
                    assert m1["upstream_cached_tokens_total"] == 1800, f"{label}: {m1}"
                    assert abs(m1["real_upstream_cache_hit_ratio"] - 0.9) < 1e-6, f"{label}: {m1}"

                    _, _, prom_raw = _http_call("GET", f"{base}/metrics/prometheus")
                    prom = prom_raw.decode("utf-8")
                    assert "ctxir_proxy_upstream_usage_responses_total 3" in prom, label
                    assert "ctxir_proxy_upstream_prompt_tokens_total 2420" in prom, label
                    assert "ctxir_proxy_upstream_cached_tokens_total 1800" in prom, label
                    assert "ctxir_proxy_real_upstream_cache_hit_ratio 0.9" in prom, label
        finally:
            rs_proc.terminate()
            try:
                rs_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                rs_proc.kill()
    finally:
        up.shutdown()
        up.server_close()
