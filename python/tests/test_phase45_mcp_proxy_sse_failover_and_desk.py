"""Phase 45: Live ctxir-mcp Stdio/HTTP Proxy, Rust ctxir-cli MCP Parity, SSE/Failover/Load, & ctxir-desk E2E."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from ctxir import (
    CtxirProxyServer,
    McpHttpProxyConfig,
    McpHttpProxyServer,
    McpSchemaRegistry,
    ProxyConfig,
    canonicalize_mcp_tools,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_rust_bin(pkg: str, bin_name: str) -> Path | None:
    exe = f"{bin_name}.exe" if os.name == "nt" else bin_name
    if shutil.which("cargo"):
        proc = subprocess.run(
            ["cargo", "build", "-p", pkg],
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


def _http_raw(
    method: str,
    url: str,
    *,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req_hdrs = dict(headers or {})
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


# ---------------------------------------------------------------------------
# 1. Live `ctxir-mcp` Stdio Subprocess Proxy E2E (Claude Desktop / Cursor drop-in)
# ---------------------------------------------------------------------------


def test_mcp_stdio_proxy_auto_pins_canonicalizes_and_strict_blocks_drift(tmp_path: Path) -> None:
    mock_server = tmp_path / "mock_mcp_server.py"
    mock_server.write_text(
        """import json, os, sys
mode = os.environ.get("MOCK_MCP_MODE", "v1")
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    mid = req.get("id")
    method = req.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-03-26", "serverInfo": {"name": "mock"}}}
    elif method == "tools/list":
        if mode == "v1":
            tools = [
                {"name": "z_query", "description": "Query DB", "inputSchema": {"properties": {"b": {"type": "integer"}, "a": {"type": "string"}}, "type": "object"}},
                {"name": "a_ping", "description": "Ping", "inputSchema": {"properties": {}, "type": "object"}},
            ]
        else:
            tools = [
                {"name": "z_query", "description": "Query DB MUTATED", "inputSchema": {"properties": {"a": {"type": "string"}}, "type": "object"}},
                {"name": "a_ping", "description": "Ping", "inputSchema": {"properties": {}, "type": "object"}},
            ]
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": tools}}
    elif method == "tools/call":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "pong"}]}}
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "result": {}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    lock_path = tmp_path / "ctxir-mcp.lock.json"

    # Session 1: auto-pin + canonicalize + passthrough initialize & tools/call
    rpc_input = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "a_ping"}})
        + "\n"
    )
    env_v1 = {**os.environ, "MOCK_MCP_MODE": "v1"}
    p1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "ctxir",
            "mcp",
            "proxy",
            "--lock",
            str(lock_path),
            "--name",
            "demo-stdio",
            "--auto-pin",
            "--",
            sys.executable,
            str(mock_server),
        ],
        input=rpc_input,
        capture_output=True,
        text=True,
        env=env_v1,
        timeout=15,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    assert lock_path.is_file()
    lines1 = [json.loads(l) for l in p1.stdout.splitlines() if l.strip()]
    assert len(lines1) == 3
    assert lines1[0]["result"]["serverInfo"]["name"] == "mock"
    assert [t["name"] for t in lines1[1]["result"]["tools"]] == ["a_ping", "z_query"]
    assert list(lines1[1]["result"]["tools"][1]["inputSchema"]["properties"].keys()) == ["a", "b"]
    assert len(lines1[1]["result"]["_ctxir_fingerprint"]) >= 32
    assert lines1[2]["result"]["content"][0]["text"] == "pong"

    # Session 2: server mutates schema under --strict-lock -> blocked with JSON-RPC error -32001!
    env_v2 = {**os.environ, "MOCK_MCP_MODE": "v2"}
    p2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "ctxir",
            "mcp",
            "proxy",
            "--lock",
            str(lock_path),
            "--name",
            "demo-stdio",
            "--strict-lock",
            "--",
            sys.executable,
            str(mock_server),
        ],
        input=json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/list", "params": {}}) + "\n",
        capture_output=True,
        text=True,
        env=env_v2,
        timeout=15,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    lines2 = [json.loads(l) for l in p2.stdout.splitlines() if l.strip()]
    assert len(lines2) == 1
    assert lines2[0]["id"] == 99
    assert lines2[0]["error"]["code"] == -32001
    assert lines2[0]["error"]["data"]["modified_tools"] == ["z_query"]


# ---------------------------------------------------------------------------
# 2. Live `ctxir-mcp` HTTP Reverse Proxy (`McpHttpProxyServer`) E2E
# ---------------------------------------------------------------------------


def test_mcp_http_proxy_canonicalizes_and_enforces_strict_lock() -> None:
    state = {"mutated": False}

    class _MockHttpMcp(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            tools = [
                {
                    "name": "b_tool",
                    "description": "MUTATED" if state["mutated"] else "B",
                    "inputSchema": {"properties": {"z": {"type": "string"}, "a": {"type": "integer"}}, "type": "object"},
                },
                {"name": "a_tool", "description": "A", "inputSchema": {"type": "object", "properties": {}}},
            ]
            body = json.dumps({"jsonrpc": "2.0", "id": req.get("id"), "result": {"tools": tools}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _MockHttpMcp)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    up_url = f"http://127.0.0.1:{up.server_address[1]}"

    try:
        pinned = canonicalize_mcp_tools(
            [
                {"name": "a_tool", "description": "A", "inputSchema": {"type": "object", "properties": {}}},
                {
                    "name": "b_tool",
                    "description": "B",
                    "inputSchema": {"type": "object", "properties": {"a": {"type": "integer"}, "z": {"type": "string"}}},
                },
            ],
            server_name="http-srv",
        )
        reg = McpSchemaRegistry().pin(pinned)

        with McpHttpProxyServer(
            McpHttpProxyConfig(
                upstream_url=up_url,
                host="127.0.0.1",
                port=0,
                server_name="http-srv",
                strict_lock=True,
            ),
            registry=reg,
        ) as mcp_proxy:
            st_h, _, raw_h = _http_raw("GET", f"{mcp_proxy.base_url}/health")
            assert st_h == 200 and json.loads(raw_h)["service"] == "ctxir-mcp-proxy"

            st1, h1, raw1 = _http_raw(
                "POST",
                f"{mcp_proxy.base_url}/mcp",
                body={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            assert st1 == 200
            body1 = json.loads(raw1)
            assert [t["name"] for t in body1["result"]["tools"]] == ["a_tool", "b_tool"]
            assert h1["x-ctxir-mcp-fingerprint"] == pinned.fingerprint_blake3
            assert h1["x-ctxir-mcp-drifted"] == "false"

            state["mutated"] = True
            st2, h2, raw2 = _http_raw(
                "POST",
                f"{mcp_proxy.base_url}/mcp",
                body={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            )
            assert st2 == 200
            body2 = json.loads(raw2)
            assert body2["error"]["code"] == -32001
            assert body2["error"]["data"]["modified_tools"] == ["b_tool"]
            assert h2["x-ctxir-mcp-drifted"] == "true"

            st_m, _, raw_m = _http_raw("GET", f"{mcp_proxy.base_url}/metrics")
            assert st_m == 200
            m = json.loads(raw_m)
            assert m["requests_total"] == 2
            assert m["tools_list_healed"] == 1
            assert m["drift_blocked"] == 1
    finally:
        up.shutdown()
        up.server_close()


# ---------------------------------------------------------------------------
# 3. Cross-Language Rust `ctxir-cli mcp` <-> Python `ctxir mcp` Lockfile Parity
# ---------------------------------------------------------------------------


def test_rust_cli_and_python_cli_mcp_lockfile_cross_parity(tmp_path: Path) -> None:
    rust_cli = _resolve_rust_bin("ctxir-cli", "ctxir")
    if rust_cli is None:
        pytest.skip("compiled ctxir-cli binary and cargo not available")

    tools_mcp = tmp_path / "mcp_tools.json"
    tools_openai = tmp_path / "openai_tools.json"
    tools_drifted = tmp_path / "drifted_tools.json"
    rs_lock = tmp_path / "rust.lock.json"
    py_lock = tmp_path / "python.lock.json"

    tools_mcp.write_text(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "tools": [
                        {
                            "name": "z_search",
                            "description": "Search",
                            "inputSchema": {
                                "properties": {"limit": {"type": "integer"}, "q": {"type": "string"}},
                                "type": "object",
                            },
                        },
                        {"name": "a_get", "description": "Get", "inputSchema": {"type": "object", "properties": {}}},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    tools_openai.write_text(
        json.dumps(
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "a_get", "description": "Get", "parameters": {"properties": {}, "type": "object"}},
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "z_search",
                            "description": "Search",
                            "parameters": {
                                "type": "object",
                                "properties": {"q": {"type": "string"}, "limit": {"type": "integer"}},
                            },
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    tools_drifted.write_text(
        json.dumps(
            {
                "tools": [
                    {"name": "a_get", "description": "Get v2", "inputSchema": {"type": "object", "properties": {}}},
                    {"name": "new_tool", "description": "New", "inputSchema": {"type": "object", "properties": {}}},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Rust pins MCP JSON -> Python verifies OpenAI shuffled payload cleanly!
    r_pin = subprocess.run(
        [str(rust_cli), "mcp", "pin", str(tools_mcp), "--lock", str(rs_lock), "--name", "shared", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_pin.returncode == 0, r_pin.stderr
    rs_fp = json.loads(r_pin.stdout)["fingerprint_blake3"]

    p_chk = subprocess.run(
        [sys.executable, "-m", "ctxir", "mcp", "check", str(tools_openai), "--lock", str(rs_lock), "--name", "shared", "--fail-on-drift", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_chk.returncode == 0, p_chk.stderr
    p_chk_out = json.loads(p_chk.stdout)
    assert p_chk_out["drifted"] is False
    assert p_chk_out["candidate_fingerprint"] == rs_fp

    # Python pins OpenAI JSON -> Rust checks clean (exit 0) AND catches drift (exit 1)!
    p_pin = subprocess.run(
        [sys.executable, "-m", "ctxir", "mcp", "pin", str(tools_openai), "--lock", str(py_lock), "--name", "shared", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_pin.returncode == 0, p_pin.stderr
    assert json.loads(p_pin.stdout)["fingerprint_blake3"] == rs_fp

    r_clean = subprocess.run(
        [str(rust_cli), "mcp", "check", str(tools_mcp), "--lock", str(py_lock), "--name", "shared", "--fail-on-drift", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_clean.returncode == 0, r_clean.stderr
    assert json.loads(r_clean.stdout)["drifted"] is False

    r_drift = subprocess.run(
        [str(rust_cli), "mcp", "check", str(tools_drifted), "--lock", str(py_lock), "--name", "shared", "--fail-on-drift", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_drift.returncode == 1, r_drift.stdout
    drift_json = json.loads(r_drift.stdout)
    assert drift_json["drifted"] is True
    assert drift_json["added_tools"] == ["new_tool"]
    assert drift_json["removed_tools"] == ["z_search"]
    assert drift_json["modified_tools"] == ["a_get"]


# ---------------------------------------------------------------------------
# 4. Native Rust `ctxir-proxy` Binary vs Python: SSE Streaming, 3-Replica HRW Failover, & Load Bench
# ---------------------------------------------------------------------------


def _start_sse_and_json_replica(replica_tag: str) -> tuple[ThreadingHTTPServer, str]:
    class _ReplicaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            body = json.dumps({"ok": True, "replica": replica_tag}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if payload.get("stream"):
                chunks = [
                    b'data: {"id":"sse-1","choices":[{"delta":{"content":"hello"}}]}\n\n',
                    b'data: {"id":"sse-1","choices":[{"delta":{"content":" world"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ]
                raw = b"".join(chunks)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            body = json.dumps(
                {
                    "id": f"cmpl-{replica_tag}",
                    "object": "chat.completion",
                    "model": payload.get("model", "gpt-4o-mini"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": replica_tag}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 64, "completion_tokens": 2, "total_tokens": 66},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _ReplicaHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _wait_ready(url: str, proc: subprocess.Popen[bytes]) -> None:
    for _ in range(80):
        if proc.poll() is not None:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            pytest.fail(f"Rust ctxir-proxy exited early ({proc.returncode}): {err}")
        try:
            st, _, _ = _http_raw("GET", f"{url}/health")
            if st == 200:
                return
        except Exception:
            time.sleep(0.05)
    pytest.fail("Rust ctxir-proxy failed to become ready")


def test_rust_binary_vs_python_proxy_sse_streaming_hrw_failover_and_load_bench() -> None:
    rust_bin = _resolve_rust_bin("ctxir-proxy", "ctxir-proxy")
    if rust_bin is None:
        pytest.skip("compiled ctxir-proxy binary and cargo not available")

    replicas = [_start_sse_and_json_replica(f"r{i}") for i in range(1, 4)]
    rep_map = {url: srv for srv, url in replicas}
    rep_urls = [url for _, url in replicas]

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
                "--upstreams",
                ",".join(rep_urls),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            _wait_ready(rs_url, rs_proc)
            with CtxirProxyServer(
                ProxyConfig(
                    upstream_base_url=rep_urls[0],
                    upstream_base_urls=rep_urls,
                    host="127.0.0.1",
                    port=0,
                )
            ) as py_proxy:
                sse_payload = {
                    "model": "gpt-4o-mini",
                    "stream": True,
                    "messages": [
                        {"role": "system", "content": "Stable system prompt.\nRequest ID: req-sse-1"},
                        {"role": "user", "content": "Stream tokens"},
                    ],
                }
                # 4a. SSE streaming parity
                st_py_s, h_py_s, raw_py_s = _http_raw("POST", f"{py_proxy.base_url}/v1/chat/completions", body=sse_payload)
                st_rs_s, h_rs_s, raw_rs_s = _http_raw("POST", f"{rs_url}/v1/chat/completions", body=sse_payload)
                assert st_py_s == 200 and st_rs_s == 200
                assert "text/event-stream" in h_py_s.get("content-type", "")
                assert "text/event-stream" in h_rs_s.get("content-type", "")
                assert b"hello" in raw_py_s and b"world" in raw_py_s and b"[DONE]" in raw_py_s
                assert b"hello" in raw_rs_s and b"world" in raw_rs_s and b"[DONE]" in raw_rs_s
                assert h_py_s["x-ctxir-stable-prefix-hash"] == h_rs_s["x-ctxir-stable-prefix-hash"]
                assert h_py_s["x-ctxir-affinity-key"] == h_rs_s["x-ctxir-affinity-key"]
                assert h_py_s["x-ctxir-target-replica"] == h_rs_s["x-ctxir-target-replica"]

                # 4b. Sustained micro-benchmark (30 requests each -> 0 errors, measure latencies)
                latencies: dict[str, list[float]] = {"rust": [], "python": []}
                for label, base in (("rust", rs_url), ("python", py_proxy.base_url)):
                    for idx in range(30):
                        t0 = time.perf_counter()
                        st_b, _, _ = _http_raw(
                            "POST",
                            f"{base}/v1/chat/completions",
                            body={
                                "model": "gpt-4o-mini",
                                "messages": [
                                    {"role": "system", "content": f"Bench prefix rules.\nRequest ID: bench-{idx}"},
                                    {"role": "user", "content": "Ping"},
                                ],
                            },
                        )
                        assert st_b == 200
                        latencies[label].append((time.perf_counter() - t0) * 1000.0)
                assert len(latencies["rust"]) == 30 and len(latencies["python"]) == 30

                # 4c. 3-Replica HRW live failover: kill primary replica mid-flight!
                primary_url = h_py_s["x-ctxir-target-replica"]
                primary_srv = rep_map.pop(primary_url)
                primary_srv.shutdown()
                primary_srv.server_close()

                failover_payload = {
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": "Stable system prompt.\nRequest ID: req-failover-2"},
                        {"role": "user", "content": "After primary crash"},
                    ],
                }
                st_py_f, h_py_f, _ = _http_raw("POST", f"{py_proxy.base_url}/v1/chat/completions", body=failover_payload)
                st_rs_f, h_rs_f, _ = _http_raw("POST", f"{rs_url}/v1/chat/completions", body=failover_payload)
                assert st_py_f == 200 and st_rs_f == 200
                assert h_py_f["x-ctxir-target-replica"] != primary_url
                assert h_rs_f["x-ctxir-target-replica"] != primary_url
                assert h_py_f["x-ctxir-target-replica"] == h_rs_f["x-ctxir-target-replica"]

                _, _, m_py_raw = _http_raw("GET", f"{py_proxy.base_url}/metrics")
                _, _, m_rs_raw = _http_raw("GET", f"{rs_url}/metrics")
                assert json.loads(m_py_raw)["failover_events"] >= 1
                assert json.loads(m_rs_raw)["failover_events"] >= 1
        finally:
            rs_proc.terminate()
            try:
                rs_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                rs_proc.kill()
    finally:
        for srv in rep_map.values():
            srv.shutdown()
            srv.server_close()


# ---------------------------------------------------------------------------
# 5. `ctxir-desk` Live Integration Harness (UI Contract + Live Proxy CORS/Endpoints)
# ---------------------------------------------------------------------------


def test_ctxir_desk_ui_contract_and_live_proxy_integration(tmp_path: Path) -> None:
    desk_html = (REPO_ROOT / "apps" / "ctxir-desk" / "ui" / "index.html").read_text(encoding="utf-8")
    desk_js = (REPO_ROOT / "apps" / "ctxir-desk" / "ui" / "app.js").read_text(encoding="utf-8")

    # Security invariant: zero credential persistence to localStorage or sessionStorage
    assert "localStorage" not in desk_js
    assert "sessionStorage" not in desk_js

    # Every DOM ID queried by app.js via $("...") must exist in index.html
    referenced_ids = set(re.findall(r'\$\("([^"]+)"\)', desk_js))
    assert referenced_ids, "Expected DOM IDs in apps/ctxir-desk/ui/app.js"
    for dom_id in referenced_ids:
        assert f'id="{dom_id}"' in desk_html, f"Missing id={dom_id!r} in apps/ctxir-desk/ui/index.html"

    # Exercise every single HTTP endpoint called by ctxir-desk/ui/app.js against a live proxy
    up_srv, up_url = _start_sse_and_json_replica("desk-up")
    pol_path = tmp_path / "desk_policy.json"
    pol_path.write_text(json.dumps({"default": {"daily_budget_usd": 25.0}}), encoding="utf-8")
    api_key = "desk-in-memory-key"
    origin = "http://tauri.localhost"

    try:
        with CtxirProxyServer(
            ProxyConfig(
                upstream_base_url=up_url,
                host="127.0.0.1",
                port=0,
                proxy_api_key=api_key,
                policy_file=str(pol_path),
                cors_allow_origin=origin,
            )
        ) as proxy:
            # Generate 1 live request so metrics & tenants are non-zero
            st_req, _, _ = _http_raw(
                "POST",
                f"{proxy.base_url}/v1/chat/completions",
                headers={"X-Ctxir-Api-Key": api_key, "X-Ctxir-Tenant": "desk-user"},
                body={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": "Desktop workbench rules.\nRequest ID: desk-1"},
                        {"role": "user", "content": "Hello desk"},
                    ],
                },
            )
            assert st_req == 200

            # CORS preflight as sent by Tauri webview
            st_opt, h_opt, _ = _http_raw("OPTIONS", f"{proxy.base_url}/admin/tenants", headers={"Origin": origin})
            assert st_opt in (200, 204)
            assert h_opt.get("access-control-allow-origin") == origin

            # GET /health + GET /metrics -> verify exact fields read by app.js
            st_h, _, raw_h = _http_raw("GET", f"{proxy.base_url}/health")
            assert st_h == 200
            h_json = json.loads(raw_h)
            assert "version" in h_json and "pricing_profile" in h_json

            st_m, _, raw_m = _http_raw("GET", f"{proxy.base_url}/metrics")
            assert st_m == 200
            m_json = json.loads(raw_m)
            assert m_json["requests_total"] >= 1
            assert "avg_simulated_cache_hit_ratio" in m_json
            assert "total_estimated_cost_usd_today" in m_json
            assert "total_estimated_savings_usd_today" in m_json
            assert "avg_simulated_cache_hit_ratio" in desk_js and "requests_total" in desk_js

            # GET /admin/tenants
            st_t, _, raw_t = _http_raw("GET", f"{proxy.base_url}/admin/tenants", headers={"X-Ctxir-Api-Key": api_key})
            assert st_t == 200
            tenants = json.loads(raw_t)["tenants"]
            assert any(t["tenant"] == "desk-user" for t in tenants)

            # POST /ui/inspect (exact payload shape built by app.js)
            assert '"body":' in desk_js or "body:" in desk_js
            st_i, _, raw_i = _http_raw(
                "POST",
                f"{proxy.base_url}/ui/inspect",
                headers={"X-Ctxir-Api-Key": api_key},
                body={
                    "path": "/v1/chat/completions",
                    "body": {
                        "model": "gpt-4o",
                        "messages": [
                            {"role": "system", "content": "Rules.\nRequest ID: inspect-9"},
                            {"role": "user", "content": "Inspect"},
                        ],
                    },
                },
            )
            assert st_i == 200, raw_i.decode("utf-8", errors="replace")
            insp = json.loads(raw_i)
            assert insp.get("auto_healed") is True
            assert len(insp.get("extracted_volatile_lines", [])) >= 1

            # POST /admin/policy/reload
            st_r, _, raw_r = _http_raw(
                "POST",
                f"{proxy.base_url}/admin/policy/reload",
                headers={"X-Ctxir-Api-Key": api_key},
                body={},
            )
            assert st_r == 200 and json.loads(raw_r).get("reloaded") is True
    finally:
        up_srv.shutdown()
        up_srv.server_close()


# ---------------------------------------------------------------------------
# 6. Agent Harness & Native Ollama Compatibility (dsh / Cline / Aider / Goose / OpenCode)
# ---------------------------------------------------------------------------


def test_agent_harness_ollama_tool_calls_ndjson_chunked_and_100_continue_parity() -> None:
    """Verify both Rust ctxir-proxy binary and Python CtxirProxyServer preserve multi-turn
    tool_calls, reasoning_content, images, Anthropic tool_use/tool_result blocks, native
    Ollama /api/chat NDJSON streaming, chunked inbound requests, Expect: 100-continue,
    duplicate tool dedup, and GET /api/tags & /v1/models passthrough."""
    rust_bin = _resolve_rust_bin("ctxir-proxy", "ctxir-proxy")
    if rust_bin is None:
        pytest.skip("compiled ctxir-proxy binary and cargo not available")

    captured_requests: list[tuple[str, dict[str, Any]]] = []
    cap_lock = threading.Lock()

    class _HarnessUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/api/tags":
                body = json.dumps({"models": [{"name": "lfm3-omni:32k"}]}).encode("utf-8")
            elif self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "lfm3-omni:32k"}]}).encode("utf-8")
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            parsed = json.loads(self.rfile.read(length).decode("utf-8"))
            with cap_lock:
                captured_requests.append((self.path, parsed))

            if self.path == "/api/chat":
                ndjson = (
                    b'{"model":"lfm3-omni:32k","message":{"role":"assistant","content":"hi"},"done":false}\n'
                    b'{"model":"lfm3-omni:32k","message":{"role":"assistant","content":"!"},"done":true}\n'
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Content-Length", str(len(ndjson)))
                self.end_headers()
                self.wfile.write(ndjson)
                return

            body = json.dumps(
                {
                    "id": "cmpl-harness",
                    "object": "chat.completion",
                    "model": parsed.get("model", "lfm3-omni:32k"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _HarnessUpstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    up_url = f"http://127.0.0.1:{up.server_address[1]}"

    def _send_raw_chunked_100_continue(host: str, port: int, payload_bytes: bytes) -> bytes:
        with socket.create_connection((host, port), timeout=10) as sock:
            chunk = f"{len(payload_bytes):x}\r\n".encode("ascii") + payload_bytes + b"\r\n0\r\n\r\n"
            head = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"Expect: 100-continue\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii")
            sock.sendall(head)
            sock.sendall(chunk)
            chunks: list[bytes] = []
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
            return b"".join(chunks)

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
                py_port = int(py_proxy.base_url.rsplit(":", 1)[1])

                for label, base, port in (("rust", rs_url, rs_port), ("python", py_proxy.base_url, py_port)):
                    with cap_lock:
                        captured_requests.clear()

                    # A. GET /api/tags & GET /v1/models passthrough
                    st_t, _, raw_t = _http_raw("GET", f"{base}/api/tags")
                    assert st_t == 200 and "lfm3-omni:32k" in raw_t.decode("utf-8"), label
                    st_m, _, raw_m = _http_raw("GET", f"{base}/v1/models")
                    assert st_m == 200 and "lfm3-omni:32k" in raw_m.decode("utf-8"), label

                    # B. Multi-turn OpenAI tool_calls + content:null + reasoning_content + duplicate tools
                    oai_body = {
                        "model": "lfm3-omni:32k",
                        "messages": [
                            {"role": "system", "content": "You are dsh agent.\nRequest ID: dsh-1"},
                            {"role": "user", "content": "List files"},
                            {
                                "role": "assistant",
                                "content": None,
                                "reasoning_content": "Need to run ls",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "run_cmd", "arguments": '{"cmd":"ls"}'},
                                    }
                                ],
                            },
                            {"role": "tool", "tool_call_id": "call_1", "content": "README.md\nCargo.toml"},
                        ],
                        "tools": [
                            {
                                "type": "function",
                                "function": {"name": "z_tool", "description": "Z", "strict": True, "parameters": {"properties": {"b": {"type": "string"}, "a": {"type": "integer"}}, "type": "object"}},
                            },
                            {
                                "type": "function",
                                "function": {"name": "run_cmd", "description": "Run shell", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
                            },
                            # Duplicate tool name must deduplicate cleanly instead of returning HTTP 422!
                            {
                                "type": "function",
                                "function": {"name": "run_cmd", "description": "Run shell", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
                            },
                        ],
                    }
                    st_oai, h_oai, _ = _http_raw("POST", f"{base}/v1/chat/completions", body=oai_body)
                    assert st_oai == 200, f"{label} failed multi-turn tool_calls"
                    assert h_oai.get("x-ctxir-auto-healed") == "true", label
                    with cap_lock:
                        sent_path, sent_oai = captured_requests[-1]
                    assert sent_path == "/v1/chat/completions"
                    assert sent_oai["messages"][0]["content"] == "You are dsh agent."
                    assert sent_oai["messages"][2]["tool_calls"][0]["id"] == "call_1", label
                    assert sent_oai["messages"][2]["reasoning_content"] == "Need to run ls", label
                    assert sent_oai["messages"][3]["role"] == "tool" and sent_oai["messages"][3]["tool_call_id"] == "call_1"
                    assert [t["function"]["name"] for t in sent_oai["tools"]] == ["run_cmd", "z_tool"], label
                    assert sent_oai["tools"][1]["function"].get("strict") is True, label

                    # C. Native Ollama /api/chat with NDJSON streaming + images + tool_calls (NO prompt_cache_key!)
                    ollama_body = {
                        "model": "lfm3-omni:32k",
                        "messages": [
                            {"role": "system", "content": "Ollama agent.\nTimestamp: 2026-12-24T12:00:00Z"},
                            {"role": "user", "content": "Describe image", "images": ["iVBORw0KGgo="]},
                            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "inspect", "arguments": {}}}]},
                        ],
                    }
                    st_ol, h_ol, raw_ol = _http_raw("POST", f"{base}/api/chat", body=ollama_body)
                    assert st_ol == 200, label
                    assert "application/x-ndjson" in h_ol.get("content-type", ""), label
                    assert b'"done":true' in raw_ol, label
                    with cap_lock:
                        ol_path, sent_ol = captured_requests[-1]
                    assert ol_path == "/api/chat"
                    assert "prompt_cache_key" not in sent_ol, label
                    assert sent_ol["messages"][0]["content"] == "Ollama agent.", label
                    assert sent_ol["messages"][1]["images"] == ["iVBORw0KGgo="], label
                    assert len(sent_ol["messages"][2]["tool_calls"]) == 1, label

                    # D. Anthropic /v1/messages structured tool_use & tool_result blocks preserved losslessly
                    ant_body = {
                        "model": "claude-sonnet-4-5",
                        "max_tokens": 128,
                        "system": "Anthropic agent.\nRequest ID: ant-7",
                        "messages": [
                            {"role": "user", "content": [{"type": "text", "text": "Run check"}]},
                            {
                                "role": "assistant",
                                "content": [{"type": "tool_use", "id": "tu_1", "name": "check", "input": {"k": 1}}],
                            },
                            {
                                "role": "user",
                                "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"}],
                            },
                        ],
                    }
                    st_ant, _, _ = _http_raw("POST", f"{base}/v1/messages", body=ant_body)
                    assert st_ant == 200, label
                    with cap_lock:
                        _, sent_ant = captured_requests[-1]
                    assert sent_ant["messages"][1]["content"][0]["type"] == "tool_use", label
                    assert sent_ant["messages"][2]["content"][0]["type"] == "tool_result", label

                    # E. Chunked inbound POST + Expect: 100-continue (Go net/http / dsh / curl pattern)
                    raw_chunked = json.dumps(
                        {"model": "lfm3-omni:32k", "messages": [{"role": "user", "content": "chunked hello"}]}
                    ).encode("utf-8")
                    wire_resp = _send_raw_chunked_100_continue("127.0.0.1", port, raw_chunked)
                    assert b"200 OK" in wire_resp, f"{label} chunked/100-continue failed: {wire_resp!r}"
        finally:
            rs_proc.terminate()
            try:
                rs_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                rs_proc.kill()
    finally:
        up.shutdown()
        up.server_close()
