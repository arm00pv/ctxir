"""Phase 50 tests: sticky --compact-above-tokens num_ctx watermark guard and
--prefix-affinity-queue single-slot KV-prefix coalescing scheduler across both
Python `CtxirProxyServer` and compiled native Rust `ctxir-proxy` binary.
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

from ctxir.prefix_healer import PrefixAffinityScheduler, estimate_messages_tokens
from ctxir.proxy import CtxirProxyServer, ProxyConfig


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


class _OrderedMockUpstream:
    """Mock single-slot upstream that sleeps briefly so concurrent callers queue cleanly."""

    def __init__(self, delay_s: float = 0.08) -> None:
        self.delay_s = delay_s
        self.received_order: list[str] = []
        self.received_bodies: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(n) if n > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                tag = str((body.get("messages") or [{}])[-1].get("content") or "")
                with parent._lock:
                    parent.received_order.append(tag)
                    parent.received_bodies.append(body)
                if parent.delay_s > 0:
                    time.sleep(parent.delay_s)
                resp = json.dumps(
                    {
                        "id": "chatcmpl-p50",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": f"reply:{tag}"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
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


def test_prefix_affinity_scheduler_coalesces_same_prefix_and_prevents_starvation() -> None:
    sched = PrefixAffinityScheduler(max_streak=2)
    order: list[tuple[str, bool]] = []
    lock = threading.Lock()
    a1_entered = threading.Event()
    release_a1 = threading.Event()

    def run_task(label: str, key: str, hold: bool = False) -> None:
        with sched.slot(key) as reordered:
            with lock:
                order.append((label, reordered))
            if hold:
                a1_entered.set()
                release_a1.wait(timeout=3.0)

    t_a1 = threading.Thread(target=run_task, args=("A1", "prefix-A", True))
    t_a1.start()
    assert a1_entered.wait(timeout=2.0)

    # Queue in worst-case interleaved arrival order: B1, A2, A3
    t_b1 = threading.Thread(target=run_task, args=("B1", "prefix-B"))
    t_b1.start()
    time.sleep(0.03)
    t_a2 = threading.Thread(target=run_task, args=("A2", "prefix-A"))
    t_a2.start()
    time.sleep(0.03)
    t_a3 = threading.Thread(target=run_task, args=("A3", "prefix-A"))
    t_a3.start()
    time.sleep(0.03)

    release_a1.set()
    for t in (t_a1, t_b1, t_a2, t_a3):
        t.join(timeout=3.0)

    # max_streak=2: A1 (streak 1) -> A2 (reordered ahead of B1, streak 2) -> B1 (anti-starvation!) -> A3
    labels = [x[0] for x in order]
    assert labels == ["A1", "A2", "B1", "A3"], f"unexpected dispatch order: {order}"
    assert order[1][1] is True, "A2 should be marked as reordered"
    assert order[2][1] is False


def test_estimate_messages_tokens_monotonic() -> None:
    m1 = [{"role": "system", "content": "a" * 400}, {"role": "user", "content": "hi"}]
    m2 = m1 + [{"role": "tool", "content": "b" * 2000}]
    assert estimate_messages_tokens(m1) >= 100
    assert estimate_messages_tokens(m2) > estimate_messages_tokens(m1) + 450


def _exercise_watermark_and_prefix_queue(base_url: str, upstream: _OrderedMockUpstream) -> None:
    # 1. Auto-adaptive watermark (--compact-above-tokens 700, --compact-tool-chars 300):
    #    Short session (~450 tokens) stays 100% verbatim; once raw prompt exceeds 700 tokens,
    #    stale tool output compacts cleanly and STAYS compacted monotonically on the next turn!
    tool_1 = "START_1\n" + ("log line alpha\n" * 80) + "END_1"  # ~1200 chars (~300 toks)
    short_msgs = [
        {"role": "system", "content": "Static system for watermark test."},
        {"role": "user", "content": "Step 1"},
        {"role": "tool", "tool_call_id": "tc-1", "content": tool_1},
        {"role": "assistant", "content": "Ok 1"},
        {"role": "user", "content": "Step 2"},
        {"role": "assistant", "content": "Ok 2"},
        {"role": "user", "content": "Step 3"},
        {"role": "assistant", "content": "Ok 3"},
        {"role": "user", "content": "UNDER_WATERMARK"},
    ]
    code, hdrs, _ = _http_json(
        f"{base_url}/v1/chat/completions",
        method="POST",
        payload={"model": "lfm3:latest", "messages": short_msgs},
    )
    assert code == 200
    assert hdrs.get("x-ctxir-compacted-tools") is None
    assert upstream.received_bodies[-1]["messages"][2]["content"] == tool_1

    # Add a large recent tool output so total raw tokens > 700 (watermark triggers!)
    tool_2 = "START_2\n" + ("log line beta verbose output\n" * 90) + "END_2"  # ~2600 chars (~650 toks)
    over_msgs = short_msgs + [
        {"role": "assistant", "content": "Running step 4"},
        {"role": "tool", "tool_call_id": "tc-2", "content": tool_2},
        {"role": "user", "content": "OVER_WATERMARK_1"},
    ]
    code, hdrs, _ = _http_json(
        f"{base_url}/v1/chat/completions",
        method="POST",
        payload={"model": "lfm3:latest", "messages": over_msgs},
    )
    assert code == 200
    assert hdrs.get("x-ctxir-compacted-tools") == "1"
    compacted_turn_a = upstream.received_bodies[-1]["messages"][2]["content"]
    assert "[ctxir:compacted " in compacted_turn_a

    # Next turn stays monotonically compacted with byte-identical earlier prefix!
    over_msgs_2 = over_msgs + [
        {"role": "assistant", "content": "Done 4"},
        {"role": "user", "content": "OVER_WATERMARK_2"},
    ]
    code, hdrs, _ = _http_json(
        f"{base_url}/v1/chat/completions",
        method="POST",
        payload={"model": "lfm3:latest", "messages": over_msgs_2},
    )
    assert code == 200
    assert hdrs.get("x-ctxir-compacted-tools") == "1"
    assert upstream.received_bodies[-1]["messages"][2]["content"] == compacted_turn_a

    # 2. Concurrent Prefix-Affinity Queue: send A1, then while A1 is in flight send B1 and A2
    #    Verify A2 is coalesced ahead of B1 (execution order: A1 -> A2 -> B1) and emits
    #    X-Ctxir-Queue-Reordered: true + increments prefix_queue_reordered_total!
    upstream.received_order.clear()
    sys_a = "You are Agent Alpha. Specialized exclusively in Rust compiler diagnostics and AST passes."
    sys_b = "You are Agent Beta. Specialized exclusively in Kubernetes Helm charts and SQL migrations."

    results: dict[str, dict[str, str]] = {}

    def fire(tag: str, sys_prompt: str) -> None:
        _, h, _ = _http_json(
            f"{base_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "lfm3:latest",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": tag},
                ],
            },
        )
        results[tag] = h

    t1 = threading.Thread(target=fire, args=("A1", sys_a))
    t2 = threading.Thread(target=fire, args=("B1", sys_b))
    t3 = threading.Thread(target=fire, args=("A2", sys_a))
    t1.start()
    time.sleep(0.025)
    t2.start()
    time.sleep(0.025)
    t3.start()
    for t in (t1, t2, t3):
        t.join(timeout=10.0)

    assert upstream.received_order == ["A1", "A2", "B1"], (
        f"expected prefix-coalesced order ['A1', 'A2', 'B1'], got {upstream.received_order}"
    )
    assert results["A2"].get("x-ctxir-queue-reordered") == "true"

    _, _, metrics = _http_json(f"{base_url}/metrics")
    assert metrics["prefix_queue_reordered_total"] >= 1
    _, prom = _http_text(f"{base_url}/metrics/prometheus")
    assert "ctxir_proxy_prefix_queue_reordered_total" in prom


def test_rust_and_python_proxy_parity_watermark_and_prefix_affinity_queue() -> None:
    up_py = _OrderedMockUpstream(delay_s=0.12)
    try:
        cfg = ProxyConfig(
            host="127.0.0.1",
            port=0,
            upstream_base_url=up_py.base_url,
            compact_tool_chars=300,
            compact_above_tokens=700,
            prefix_affinity_queue=True,
        )
        with CtxirProxyServer(cfg) as py_proxy:
            _exercise_watermark_and_prefix_queue(py_proxy.base_url, up_py)
    finally:
        up_py.close()

    rust_bin = _resolve_rust_proxy_bin()
    if rust_bin is None:
        pytest.skip("ctxir-proxy Rust binary not available")

    up_rs = _OrderedMockUpstream(delay_s=0.12)
    port = _pick_free_port()
    proc = subprocess.Popen(
        [
            str(rust_bin),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--upstream",
            up_rs.base_url,
            "--compact-tool-chars",
            "300",
            "--compact-above-tokens",
            "700",
            "--prefix-affinity-queue",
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
        _exercise_watermark_and_prefix_queue(base_url, up_rs)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        up_rs.close()
