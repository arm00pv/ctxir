"""Phase 44: ctxir-mcp canonicalizer/lockfile/interceptor + Native Rust vs Python Proxy Black-Box Parity."""

from __future__ import annotations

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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from ctxir import (
    CtxirProxyServer,
    CtxirPulseServer,
    McpJsonRpcInterceptor,
    McpSchemaRegistry,
    ProxyConfig,
    PulseConfig,
    canonicalize_mcp_tools,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Part 1: ctxir-mcp (Canonicalizer, Lockfile, Drift Detection, JSON-RPC, CLI)
# ---------------------------------------------------------------------------


def test_mcp_canonicalize_identical_blake3_across_shuffled_protocols() -> None:
    mcp_rpc = {
        "jsonrpc": "2.0",
        "id": 7,
        "result": {
            "tools": [
                {
                    "name": "z_search",
                    "description": "Search docs",
                    "inputSchema": {
                        "properties": {
                            "limit": {"type": "integer", "default": 10},
                            "query": {"type": "string"},
                        },
                        "required": ["query"],
                        "type": "object",
                    },
                },
                {
                    "name": "a_fetch",
                    "description": "Fetch URL",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                    },
                },
            ]
        },
    }
    openai_payload = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "a_fetch",
                    "description": "Fetch URL",
                    "parameters": {
                        "properties": {"url": {"type": "string"}},
                        "type": "object",
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "z_search",
                    "description": "Search docs",
                    "parameters": {
                        "type": "object",
                        "required": ["query"],
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"default": 10, "type": "integer"},
                        },
                    },
                },
            },
        ]
    }
    anthropic_list = [
        {
            "name": "z_search",
            "description": "Search docs",
            "input_schema": {
                "required": ["query"],
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"default": 10, "type": "integer"},
                },
            },
        },
        {
            "name": "a_fetch",
            "description": "Fetch URL",
            "input_schema": {"properties": {"url": {"type": "string"}}, "type": "object"},
        },
    ]

    s_mcp = canonicalize_mcp_tools(mcp_rpc, server_name="github")
    s_oai = canonicalize_mcp_tools(openai_payload, server_name="github")
    s_ant = canonicalize_mcp_tools(anthropic_list, server_name="github")

    assert s_mcp.tool_count == 2
    assert [t["name"] for t in s_mcp.tools] == ["a_fetch", "z_search"]
    assert s_mcp.fingerprint_blake3 == s_oai.fingerprint_blake3 == s_ant.fingerprint_blake3
    assert len(s_mcp.fingerprint_blake3) >= 32
    assert s_mcp.tools == s_oai.tools == s_ant.tools


def test_mcp_registry_lockfile_and_drift_detection(tmp_path: Path) -> None:
    base_tools = [
        {"name": "read_file", "description": "Read a file", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
        {"name": "list_dir", "description": "List directory", "inputSchema": {"type": "object", "properties": {"dir": {"type": "string"}}}},
    ]
    snap_v1 = canonicalize_mcp_tools(base_tools, server_name="fs")
    lock_file = tmp_path / "ctxir-mcp.lock.json"

    reg = McpSchemaRegistry().pin(snap_v1)
    reg.save_lockfile(lock_file)

    reloaded = McpSchemaRegistry.load_lockfile(lock_file)
    assert reloaded.server_names() == ["fs"]

    # Reordered tools -> clean (0 drift)
    clean_snap = canonicalize_mcp_tools(list(reversed(base_tools)), server_name="fs")
    clean_report = reloaded.check_drift(clean_snap)
    assert not clean_report.drifted
    assert not clean_report.cache_busting
    assert clean_report.added_tools == []
    assert clean_report.removed_tools == []
    assert clean_report.modified_tools == []

    # Mutated + added + removed -> pinpoints every single change
    drifted_tools = [
        {"name": "read_file", "description": "Read a file (v2 mutated)", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
        {"name": "delete_file", "description": "Delete a file", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}},
    ]
    drift_report = reloaded.check_drift(canonicalize_mcp_tools(drifted_tools, server_name="fs"))
    assert drift_report.drifted
    assert drift_report.cache_busting
    assert drift_report.added_tools == ["delete_file"]
    assert drift_report.removed_tools == ["list_dir"]
    assert drift_report.modified_tools == ["read_file"]
    assert drift_report.pinned_fingerprint != drift_report.candidate_fingerprint


def test_mcp_jsonrpc_interceptor_canonicalizes_and_strict_blocks_drift() -> None:
    pinned = canonicalize_mcp_tools(
        [
            {"name": "beta", "description": "B", "inputSchema": {"type": "object", "properties": {"x": {"type": "string"}}}},
            {"name": "alpha", "description": "A", "inputSchema": {"type": "object", "properties": {"y": {"type": "integer"}}}},
        ],
        server_name="linear",
    )
    registry = McpSchemaRegistry().pin(pinned)
    interceptor = McpJsonRpcInterceptor(registry, strict_lock=True)

    # Shuffled response matches lock -> rewritten canonically + allowed
    rpc_ok = {
        "jsonrpc": "2.0",
        "id": 42,
        "result": {
            "tools": [
                {"name": "beta", "description": "B", "inputSchema": {"properties": {"x": {"type": "string"}}, "type": "object"}},
                {"name": "alpha", "description": "A", "inputSchema": {"properties": {"y": {"type": "integer"}}, "type": "object"}},
            ]
        },
    }
    healed, snap, drift = interceptor.process_tools_list_response(rpc_ok, server_name="linear")
    assert "result" in healed and "error" not in healed
    assert [t["name"] for t in healed["result"]["tools"]] == ["alpha", "beta"]
    assert healed["result"]["_ctxir_fingerprint"] == pinned.fingerprint_blake3
    assert drift is not None and not drift.drifted

    # Drifted response under strict_lock=True -> JSON-RPC error -32001
    rpc_drift = {
        "jsonrpc": "2.0",
        "id": 43,
        "result": {
            "tools": [
                {"name": "alpha", "description": "A", "inputSchema": {"type": "object", "properties": {"y": {"type": "integer"}}}},
                {"name": "beta", "description": "B-CHANGED", "inputSchema": {"type": "object", "properties": {"x": {"type": "string"}}}},
            ]
        },
    }
    blocked, _snap2, drift2 = interceptor.process_tools_list_response(rpc_drift, server_name="linear")
    assert blocked["id"] == 43
    assert blocked["error"]["code"] == -32001
    assert blocked["error"]["data"]["modified_tools"] == ["beta"]
    assert drift2 is not None and drift2.drifted


def test_mcp_cli_pin_and_check_fail_on_drift(tmp_path: Path) -> None:
    tools_v1 = tmp_path / "tools_v1.json"
    tools_v1_shuffled = tmp_path / "tools_v1_shuffled.json"
    tools_v2_drift = tmp_path / "tools_v2_drift.json"
    lockfile = tmp_path / "ctxir-mcp.lock.json"

    t1 = [
        {"name": "b_tool", "description": "B", "inputSchema": {"type": "object", "properties": {"k": {"type": "string"}}}},
        {"name": "a_tool", "description": "A", "inputSchema": {"type": "object", "properties": {"n": {"type": "integer"}}}},
    ]
    tools_v1.write_text(json.dumps({"tools": t1}), encoding="utf-8")
    tools_v1_shuffled.write_text(json.dumps({"tools": list(reversed(t1))}), encoding="utf-8")
    tools_v2_drift.write_text(
        json.dumps({"tools": t1 + [{"name": "c_tool", "description": "C", "inputSchema": {"type": "object"}}]}),
        encoding="utf-8",
    )

    p_pin = subprocess.run(
        [sys.executable, "-m", "ctxir", "mcp", "pin", str(tools_v1), "--lock", str(lockfile), "--name", "srv1", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_pin.returncode == 0, p_pin.stderr
    assert lockfile.exists()

    p_clean = subprocess.run(
        [sys.executable, "-m", "ctxir", "mcp", "check", str(tools_v1_shuffled), "--lock", str(lockfile), "--name", "srv1", "--fail-on-drift", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_clean.returncode == 0, p_clean.stderr
    assert json.loads(p_clean.stdout)["drifted"] is False

    p_drift = subprocess.run(
        [sys.executable, "-m", "ctxir", "mcp", "check", str(tools_v2_drift), "--lock", str(lockfile), "--name", "srv1", "--fail-on-drift", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_drift.returncode == 1, p_drift.stdout
    drift_out = json.loads(p_drift.stdout)
    assert drift_out["drifted"] is True
    assert drift_out["added_tools"] == ["c_tool"]


# ---------------------------------------------------------------------------
# Part 2: Real Compiled Native Rust `ctxir-proxy` Binary vs Python Parity E2E
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_rust_proxy_binary() -> Path | None:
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
) -> tuple[int, dict[str, str], dict[str, Any]]:
    req_headers = dict(headers or {})
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        hdrs = {k.lower(): v for k, v in err.headers.items()}
        parsed = json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}
        return err.code, hdrs, parsed


def _start_stub_llm_upstream() -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            resp_body = json.dumps(
                {
                    "id": "chatcmpl-parity",
                    "object": "chat.completion",
                    "model": payload.get("model", "gpt-4o-mini"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok-parity"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 2, "total_tokens": 122},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    host, port = srv.server_address
    return srv, f"http://{host}:{port}"


def _run_parity_scenario(base_url: str, policy_path: Path, api_key: str) -> dict[str, Any]:
    # 1. Health check
    st_h, _hh, health = _http_call("GET", f"{base_url}/health")
    assert st_h == 200
    assert health.get("audit_log_enabled") is True

    auth_hdrs = {"X-Ctxir-Api-Key": api_key, "X-Ctxir-Tenant": "parity-tenant"}
    stable_sys = "You are a deterministic enterprise assistant. Always preserve prefix invariants. " * 12

    # 2. Call 1 with volatile timestamp/request-id + sensitive PII marker
    st1, h1, _b1 = _http_call(
        "POST",
        f"{base_url}/v1/chat/completions",
        headers=auth_hdrs,
        body={
            "model": "gpt-4o-mini",
            "messages": [
                {
                    "role": "system",
                    "content": f"{stable_sys}\nTimestamp: 2026-12-24T12:00:01Z\nRequest ID: req-111",
                },
                {"role": "user", "content": "Process customer SSN-999-88-7777 safely."},
            ],
        },
    )
    assert st1 == 200, f"call1 failed: {st1} {_b1}"

    # 3. Call 2 with DIFFERENT volatile lines -> MUST heal to exact same stable prefix hash!
    st2, h2, _b2 = _http_call(
        "POST",
        f"{base_url}/v1/chat/completions",
        headers=auth_hdrs,
        body={
            "model": "gpt-4o-mini",
            "messages": [
                {
                    "role": "system",
                    "content": f"{stable_sys}\nTimestamp: 2026-12-24T12:00:09Z\nRequest ID: req-222",
                },
                {"role": "user", "content": "Follow up turn for SSN-999-88-7777."},
            ],
        },
    )
    assert st2 == 200, f"call2 failed: {st2} {_b2}"

    # 4. Call 3 forbidden model -> HTTP 403 + signed HMAC webhook to CtxirPulseServer
    st3, _h3, _b3 = _http_call(
        "POST",
        f"{base_url}/v1/chat/completions",
        headers=auth_hdrs,
        body={
            "model": "forbidden-model-x",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert st3 == 403

    # 5. Admin introspection
    st_pol, _, pol_json = _http_call("GET", f"{base_url}/admin/policy", headers={"X-Ctxir-Api-Key": api_key})
    assert st_pol == 200 and "model_pricing" in pol_json

    st_ten, _, ten_json = _http_call("GET", f"{base_url}/admin/tenants", headers={"X-Ctxir-Api-Key": api_key})
    assert st_ten == 200
    assert any(t.get("tenant") == "parity-tenant" for t in ten_json.get("tenants", []))

    # 6. Hot-reload policy to allow forbidden-model-x, then verify HTTP 200
    updated_policy = json.loads(policy_path.read_text(encoding="utf-8"))
    updated_policy["default"]["allowed_models"] = ["gpt-4o-mini", "forbidden-model-x"]
    policy_path.write_text(json.dumps(updated_policy), encoding="utf-8")

    st_rel, _, rel_json = _http_call(
        "POST",
        f"{base_url}/admin/policy/reload",
        headers={"X-Ctxir-Api-Key": api_key},
        body={},
    )
    assert st_rel == 200 and rel_json.get("reloaded") is True

    st4, _h4, _b4 = _http_call(
        "POST",
        f"{base_url}/v1/chat/completions",
        headers=auth_hdrs,
        body={
            "model": "forbidden-model-x",
            "messages": [{"role": "user", "content": "Now allowed after reload"}],
        },
    )
    assert st4 == 200

    return {
        "h1_healed": h1.get("x-ctxir-auto-healed"),
        "h2_healed": h2.get("x-ctxir-auto-healed"),
        "h1_prefix_hash": h1.get("x-ctxir-stable-prefix-hash"),
        "h2_prefix_hash": h2.get("x-ctxir-stable-prefix-hash"),
        "h1_affinity": h1.get("x-ctxir-affinity-key"),
        "h2_affinity": h2.get("x-ctxir-affinity-key"),
        "h1_cost_usd": float(h1.get("x-ctxir-est-cost-usd", "0")),
        "h2_sim_hit": float(h2.get("x-ctxir-sim-cache-hit", "0")),
    }


def test_native_rust_proxy_binary_and_python_proxy_blackbox_e2e_parity(tmp_path: Path) -> None:
    rust_bin = _resolve_rust_proxy_binary()
    if rust_bin is None:
        pytest.skip("compiled ctxir-proxy binary and cargo not available")

    upstream_srv, upstream_url = _start_stub_llm_upstream()
    webhook_secret = "parity-hmac-secret-44"
    api_key = "parity-admin-key-44"

    base_policy = {
        "model_pricing": {
            "gpt-4o-mini": {"input_per_million_usd": 0.15, "cached_input_per_million_usd": 0.015},
            "forbidden-model-x": {"input_per_million_usd": 1.0, "cached_input_per_million_usd": 0.1},
        },
        "default": {
            "allowed_models": ["gpt-4o-mini"],
            "daily_budget_usd": 50.0,
        },
    }

    py_policy = tmp_path / "py_policy.json"
    rs_policy = tmp_path / "rs_policy.json"
    py_audit = tmp_path / "py_audit.jsonl"
    rs_audit = tmp_path / "rs_audit.jsonl"
    py_policy.write_text(json.dumps(base_policy), encoding="utf-8")
    rs_policy.write_text(json.dumps(base_policy), encoding="utf-8")

    try:
        with CtxirPulseServer(
            PulseConfig(host="127.0.0.1", port=0, db_path=":memory:", webhook_secret=webhook_secret)
        ) as pulse:
            # --- Run against Python CtxirProxyServer ---
            with CtxirProxyServer(
                ProxyConfig(
                    upstream_base_url=upstream_url,
                    host="127.0.0.1",
                    port=0,
                    proxy_api_key=api_key,
                    policy_file=str(py_policy),
                    audit_log_path=str(py_audit),
                    otlp_endpoint=f"{pulse.base_url}/ingest/otlp",
                    otlp_service_name="parity-python",
                    webhook_url=f"{pulse.base_url}/ingest/webhook",
                    webhook_secret=webhook_secret,
                )
            ) as py_proxy:
                py_res = _run_parity_scenario(py_proxy.base_url, py_policy, api_key)

            # --- Run against REAL Compiled Native Rust `ctxir-proxy` Binary ---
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
                    upstream_url,
                    "--proxy-api-key",
                    api_key,
                    "--policy-file",
                    str(rs_policy),
                    "--audit-log",
                    str(rs_audit),
                    "--otlp-endpoint",
                    f"{pulse.base_url}/ingest/otlp",
                    "--otlp-service-name",
                    "parity-rust",
                    "--webhook-url",
                    f"{pulse.base_url}/ingest/webhook",
                    "--webhook-secret",
                    webhook_secret,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            try:
                # Wait for Rust binary /health readiness
                ready = False
                for _ in range(80):
                    if rs_proc.poll() is not None:
                        err_out = rs_proc.stderr.read().decode("utf-8", errors="replace") if rs_proc.stderr else ""
                        pytest.fail(f"Rust ctxir-proxy exited prematurely ({rs_proc.returncode}): {err_out}")
                    try:
                        st, _, _ = _http_call("GET", f"{rs_url}/health")
                        if st == 200:
                            ready = True
                            break
                    except Exception:
                        time.sleep(0.05)
                assert ready, "Rust ctxir-proxy failed to become ready on /health"

                rs_res = _run_parity_scenario(rs_url, rs_policy, api_key)

                # Wait for async OTLP + HMAC webhooks from both proxies into CtxirPulseServer
                summary: dict[str, Any] = {}
                for _ in range(40):
                    _, _, summary = _http_call("GET", f"{pulse.base_url}/api/summary")
                    alerts = summary.get("alerts_by_type", {})
                    if (
                        alerts.get("policy_denied", 0) >= 2
                        and alerts.get("policy_reloaded", 0) >= 2
                        and summary.get("total_events", 0) >= 6
                    ):
                        break
                    time.sleep(0.1)
            finally:
                rs_proc.terminate()
                try:
                    rs_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    rs_proc.kill()

            # --- Assert 1-to-1 Parity between Native Rust Binary & Python Proxy ---
            assert py_res["h1_healed"] == "true" and py_res["h2_healed"] == "true"
            assert rs_res["h1_healed"] == "true" and rs_res["h2_healed"] == "true"
            # Volatile lines moved to Ephemeral -> root affinity key stays 100% identical across turns!
            assert py_res["h1_affinity"] == py_res["h2_affinity"]
            assert rs_res["h1_affinity"] == rs_res["h2_affinity"]
            assert py_res["h1_affinity"] == rs_res["h1_affinity"]
            # Full cumulative BLAKE3 stable prefix hashes match bit-for-bit between Rust and Python!
            assert py_res["h1_prefix_hash"] == rs_res["h1_prefix_hash"]
            assert py_res["h2_prefix_hash"] == rs_res["h2_prefix_hash"]
            assert abs(py_res["h1_cost_usd"] - rs_res["h1_cost_usd"]) < 1e-6
            assert py_res["h1_cost_usd"] > 0.0 and rs_res["h1_cost_usd"] > 0.0
            assert py_res["h2_sim_hit"] > 0.5 and rs_res["h2_sim_hit"] > 0.5
            assert abs(py_res["h2_sim_hit"] - rs_res["h2_sim_hit"]) < 1e-4

            # Both Rust binary and Python proxy delivered verified HMAC-SHA256 webhooks & OTLP spans!
            alerts = summary.get("alerts_by_type", {})
            assert alerts.get("policy_denied", 0) == 2, f"Pulse summary: {summary}"
            assert alerts.get("policy_reloaded", 0) == 2, f"Pulse summary: {summary}"
            assert summary.get("total_events", 0) >= 6, f"Pulse summary: {summary}"
            clusters = {c["cluster"]: c["requests"] for c in summary.get("clusters", [])}
            assert clusters.get("parity-rust", 0) == 3, f"Pulse summary: {summary}"
            assert clusters.get("parity-python", 0) == 3, f"Pulse summary: {summary}"

            # Zero PII & zero secret leakage in BOTH audit logs, identical governance event trace!
            for label, audit_file in (("python", py_audit), ("rust", rs_audit)):
                raw = audit_file.read_text(encoding="utf-8")
                assert "SSN-999-88-7777" not in raw, f"PII leaked in {label} audit log!"
                assert api_key not in raw, f"API key leaked in {label} audit log!"
                events = [json.loads(line)["event"] for line in raw.splitlines() if line.strip()]
                assert events == [
                    "allowed",
                    "allowed",
                    "policy_denied",
                    "policy_reloaded",
                    "allowed",
                ], f"{label}: {events}"
    finally:
        upstream_srv.shutdown()
        upstream_srv.server_close()
