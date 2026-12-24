"""Phase 49 tests: zero-regex PrefixDiffHealer, epoch-pinned tool compaction,
stream usage injection, measured TTFT, Rust-vs-Python proxy parity, and
ctxir-pulse real-upstream UI & alert-min-hit-ratio webhook triggers.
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

from ctxir.prefix_healer import PrefixDiffHealer, compact_tool_outputs_checkpoint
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
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        raw = resp.read().decode("utf-8")
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return int(resp.status), hdrs, json.loads(raw)


def _http_text(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return int(resp.status), resp.read().decode("utf-8")


def _http_sse(
    url: str,
    payload: dict[str, Any],
) -> tuple[int, dict[str, str], str]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        body = resp.read().decode("utf-8")
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return int(resp.status), hdrs, body


class _MockUpstream:
    """Mock OpenAI upstream capturing payloads and emitting usage on JSON & SSE."""

    def __init__(self) -> None:
        self.received: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    parent.received.append(body)
                time.sleep(0.005)
                if body.get("stream") is True:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    chunk1 = json.dumps(
                        {
                            "id": "chatcmpl-p49",
                            "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}],
                        }
                    )
                    self.wfile.write(f"data: {chunk1}\n\n".encode("utf-8"))
                    if (body.get("stream_options") or {}).get("include_usage") is True:
                        usage_chunk = json.dumps(
                            {
                                "id": "chatcmpl-p49",
                                "object": "chat.completion.chunk",
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": 500,
                                    "completion_tokens": 8,
                                    "total_tokens": 508,
                                    "prompt_tokens_details": {"cached_tokens": 420},
                                },
                            }
                        )
                        self.wfile.write(f"data: {usage_chunk}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                resp = json.dumps(
                    {
                        "id": "chatcmpl-p49",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "done"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 400,
                            "completion_tokens": 10,
                            "total_tokens": 410,
                            "prompt_tokens_details": {"cached_tokens": 350},
                        },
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


def test_prefix_diff_healer_discovers_non_regex_dynamic_lines_without_false_positives() -> None:
    healer = PrefixDiffHealer()
    base_rules = "\n".join(
        [
            "You are an autonomous systems architect working in a Rust monorepo.",
            "Rule 1: Always run cargo clippy with -D warnings.",
            "Rule 2: Keep zero heavy external crate dependencies in core.",
            "Rule 3: Preserve strict KV-cache stratum ordering across turns.",
            "Rule 4: Return concise diffs and verify all tests pass.",
            "Rule 5: Never mutate pinned prefix blocks mid-session.",
            "Rule 6: Cite exact file paths in every diagnostic report.",
        ]
    )

    p1 = f"{base_rules}\nStep 1 of 12\nModified files: auth.rs\nRemaining tool budget: 48 calls"
    p2 = f"{base_rules}\nStep 2 of 12\nModified files: auth.rs, db.rs\nRemaining tool budget: 47 calls"
    p3 = f"{base_rules}\nStep 3 of 12\nModified files: auth.rs, db.rs, lib.rs\nRemaining tool budget: 46 calls"

    c1, dyn1 = healer.heal_system_text(p1)
    assert dyn1 == []
    assert "Step 1 of 12" in c1

    c2, dyn2 = healer.heal_system_text(p2)
    assert len(dyn2) == 3
    assert "Step 2 of 12" in dyn2
    assert "Step 2 of 12" not in c2

    c3, dyn3 = healer.heal_system_text(p3)
    assert len(dyn3) == 3
    assert "Step 3 of 12" in dyn3
    assert c3 == c2, "Turn 2 and Turn 3 must produce byte-identical stable system prefixes"

    unrelated = "\n".join(
        [
            "You are a French culinary sommelier.",
            "Recommend Burgundy Pinot Noir pairings.",
            "Focus on terroir and vintage maturity.",
            "Keep answers poetic and warm.",
        ]
    )
    cu, dynu = healer.heal_system_text(unrelated)
    assert dynu == []
    assert cu == unrelated


def test_epoch_pinned_tool_compaction_preserves_prefix_between_checkpoints() -> None:
    big_log_1 = "BUILD_START\n" + ("compiling module alpha ... ok\n" * 80) + "BUILD_END_1"
    big_log_2 = "TEST_START\n" + ("running integration test beta ... pass\n" * 80) + "TEST_END_2"

    msgs_7 = [
        {"role": "system", "content": "Static prompt."},
        {"role": "user", "content": "Run build"},
        {"role": "tool", "tool_call_id": "tc-1", "content": big_log_1},
        {"role": "assistant", "content": "Build ok."},
        {"role": "user", "content": "Check tests"},
        {"role": "assistant", "content": "Running tests."},
        {"role": "user", "content": "Status?"},
    ]
    # 7 messages -> raw_eligible = 3 -> frontier = 0 (no compaction yet)
    out7, cnt7, saved7 = compact_tool_outputs_checkpoint(msgs_7, max_tool_chars=300)
    assert cnt7 == 0 and saved7 == 0
    assert out7[2]["content"] == big_log_1

    # 8 messages -> raw_eligible = 4 -> frontier = 4 (index 2 compacts!)
    msgs_8 = msgs_7 + [{"role": "assistant", "content": "Still running."}]
    out8, cnt8, saved8 = compact_tool_outputs_checkpoint(msgs_8, max_tool_chars=300)
    assert cnt8 == 1 and saved8 > 1500
    assert "[ctxir:compacted " in out8[2]["content"]
    assert "BUILD_START" in out8[2]["content"]
    assert "BUILD_END_1" in out8[2]["content"]

    # 9, 10, 11 messages -> frontier STAYS 4 -> prefix[:8] stays byte-identical!
    msgs_9 = msgs_8 + [{"role": "tool", "tool_call_id": "tc-2", "content": big_log_2}]
    msgs_10 = msgs_9 + [{"role": "assistant", "content": "Tests passed."}]
    msgs_11 = msgs_10 + [{"role": "user", "content": "Summarize."}]
    out9, cnt9, _ = compact_tool_outputs_checkpoint(msgs_9, max_tool_chars=300)
    out11, cnt11, _ = compact_tool_outputs_checkpoint(msgs_11, max_tool_chars=300)
    assert cnt9 == 1 and cnt11 == 1
    assert out9[:8] == out8
    assert out11[:8] == out8
    assert out11[8]["content"] == big_log_2

    # 13 messages -> raw_eligible = 9 -> frontier = 8 (index 8 is still >= frontier)
    # 14 messages -> raw_eligible = 10 -> frontier = 8; 16 messages -> frontier = 12 (index 8 compacts!)
    msgs_16 = msgs_11 + [
        {"role": "assistant", "content": "Summary done."},
        {"role": "user", "content": "Next step"},
        {"role": "assistant", "content": "Checking lint"},
        {"role": "user", "content": "Deploy?"},
        {"role": "assistant", "content": "Ready."},
    ]
    out16, cnt16, saved16 = compact_tool_outputs_checkpoint(msgs_16, max_tool_chars=300)
    assert cnt16 == 2 and saved16 > 3000
    assert "[ctxir:compacted " in out16[8]["content"]


def _exercise_proxy_phase49(base_url: str, upstream: _MockUpstream) -> None:
    static_block = "\n".join(
        [
            "You are the ctxir Phase 49 parity verification agent.",
            "Constraint A: Keep deterministic prefix serialization.",
            "Constraint B: Preserve tool calls and reasoning fields verbatim.",
            "Constraint C: Never drop user instructions.",
            "Constraint D: Report exact line counts cleanly.",
            "Constraint E: Follow repository coding standards.",
        ]
    )

    # 1. Zero-regex dynamic system prompt healing across 3 turns
    aff_keys: list[str] = []
    sent_systems: list[str] = []
    for turn in (1, 2, 3):
        sys_prompt = (
            f"{static_block}\n"
            f"Agent step {turn} of 10\n"
            f"Workspace dirty count: {turn} files"
        )
        status, hdrs, _ = _http_json(
            f"{base_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "qwen3.5:4b-32k",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"Question {turn}"},
                ],
            },
        )
        assert status == 200
        aff_keys.append(hdrs["x-ctxir-affinity-key"])
        sent_systems.append(upstream.received[-1]["messages"][0]["content"])
        if turn >= 2:
            assert hdrs.get("x-ctxir-diff-healed-lines") == "2"
            assert hdrs.get("x-ctxir-auto-healed") == "true"
            assert f"Agent step {turn} of 10" not in sent_systems[-1]
            # Dynamic lines must be relocated to the trailing ephemeral user turn
            assert f"Agent step {turn} of 10" in upstream.received[-1]["messages"][-1]["content"]

    assert sent_systems[1] == sent_systems[2], "Turns 2 and 3 system prompts must match byte-for-byte"
    assert aff_keys[1] == aff_keys[2], "Turns 2 and 3 affinity keys must match after diff-healing"

    # 2. Epoch-pinned tool-output compaction (9 messages -> frontier=4 compacts index 2)
    big_tool = "HEADER_LOG\n" + ("line of verbose compiler output\n" * 60) + "FOOTER_LOG"
    tool_msgs = [
        {"role": "system", "content": "Static system for tool compaction test."},
        {"role": "user", "content": "Build workspace"},
        {"role": "tool", "tool_call_id": "call-1", "content": big_tool},
        {"role": "assistant", "content": "Build finished."},
        {"role": "user", "content": "Check warnings"},
        {"role": "assistant", "content": "Zero warnings."},
        {"role": "user", "content": "Run tests"},
        {"role": "assistant", "content": "All green."},
        {"role": "user", "content": "Ship it"},
    ]
    status, hdrs, _ = _http_json(
        f"{base_url}/v1/chat/completions",
        method="POST",
        payload={"model": "qwen3.5:4b-32k", "messages": tool_msgs},
    )
    assert status == 200
    assert hdrs.get("x-ctxir-compacted-tools") == "1"
    fwd_tool_content = upstream.received[-1]["messages"][2]["content"]
    assert "[ctxir:compacted " in fwd_tool_content
    assert "HEADER_LOG" in fwd_tool_content and "FOOTER_LOG" in fwd_tool_content
    assert len(fwd_tool_content) < len(big_tool) // 2

    # 3. Opt-in stream_options.include_usage injection + SSE real usage extraction + TTFT
    status, _, sse_body = _http_sse(
        f"{base_url}/v1/chat/completions",
        payload={
            "model": "qwen3.5:4b-32k",
            "stream": True,
            "messages": [
                {"role": "system", "content": "Stream test."},
                {"role": "user", "content": "Hi"},
            ],
        },
    )
    assert status == 200
    assert "[DONE]" in sse_body
    assert upstream.received[-1].get("stream_options") == {"include_usage": True}

    # 4. Verify /metrics and /metrics/prometheus report Phase 49 telemetry
    _, _, metrics = _http_json(f"{base_url}/metrics")
    assert metrics["diff_healed_lines_total"] >= 4
    assert metrics["compacted_tool_outputs_total"] >= 1
    assert metrics["compacted_chars_saved_total"] >= 1000
    assert metrics["avg_ttft_ms"] > 0.0
    assert metrics["upstream_usage_responses"] >= 5
    assert metrics["upstream_cached_tokens_total"] >= 420

    _, prom = _http_text(f"{base_url}/metrics/prometheus")
    assert "ctxir_proxy_diff_healed_lines_total" in prom
    assert "ctxir_proxy_compacted_tool_outputs_total" in prom
    assert "ctxir_proxy_compacted_chars_saved_total" in prom
    assert "ctxir_proxy_avg_ttft_ms" in prom


def test_rust_and_python_proxy_parity_diff_healer_compaction_stream_usage_and_ttft() -> None:
    upstream_py = _MockUpstream()
    try:
        cfg = ProxyConfig(
            host="127.0.0.1",
            port=0,
            upstream_base_url=upstream_py.base_url,
            auto_diff_heal=True,
            compact_tool_chars=300,
            inject_stream_usage=True,
        )
        with CtxirProxyServer(cfg) as py_proxy:
            _exercise_proxy_phase49(py_proxy.base_url, upstream_py)
    finally:
        upstream_py.close()

    rust_bin = _resolve_rust_proxy_bin()
    if rust_bin is None:
        pytest.skip("ctxir-proxy Rust binary not available")

    upstream_rs = _MockUpstream()
    port = _pick_free_port()
    proc = subprocess.Popen(
        [
            str(rust_bin),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--upstream",
            upstream_rs.base_url,
            "--compact-tool-chars",
            "300",
            "--inject-stream-usage",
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

        _exercise_proxy_phase49(base_url, upstream_rs)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        upstream_rs.close()


def test_pulse_ui_real_upstream_metrics_and_alert_webhook(tmp_path: Path) -> None:
    alerts: list[dict[str, Any]] = []
    alert_ev = threading.Event()

    class AlertHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            alerts.append(body)
            alert_ev.set()
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

    sink = ThreadingHTTPServer(("127.0.0.1", 0), AlertHandler)
    sink_url = f"http://127.0.0.1:{sink.server_address[1]}/alert"
    sink_thread = threading.Thread(target=sink.serve_forever, daemon=True)
    sink_thread.start()

    try:
        db_path = str(tmp_path / "pulse_p49.db")
        cfg = PulseConfig(
            host="127.0.0.1",
            port=0,
            db_path=db_path,
            alert_webhook_url=sink_url,
            alert_min_hit_ratio=0.75,
        )
        with CtxirPulseServer(cfg) as pulse:
            # 1. Verify /ui exposes real-vs-simulated upstream metrics rendering
            code, html = _http_text(f"{pulse.base_url}/ui")
            assert code == 200
            assert "real_upstream_hit_ratio" in html
            assert "real_upstream_cost_usd" in html

            # 2. Ingest OTLP span where simulated hit ratio looks high (0.92),
            #    but real upstream cached ratio is degraded (100/1000 = 0.10 < 0.75).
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
                                        "traceId": "a" * 32,
                                        "spanId": "1" * 16,
                                        "name": "ctxir.proxy_request",
                                        "startTimeUnixNano": "1700000000000000000",
                                        "endTimeUnixNano": "1700000000100000000",
                                        "attributes": [
                                            {"key": "ctxir.tenant", "value": {"stringValue": "acme-prod"}},
                                            {"key": "gen_ai.system", "value": {"stringValue": "openai"}},
                                            {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o"}},
                                            {"key": "ctxir.sim_cache_hit_ratio", "value": {"doubleValue": 0.92}},
                                            {"key": "ctxir.input_tokens", "value": {"intValue": "1000"}},
                                            {"key": "ctxir.upstream_prompt_tokens", "value": {"intValue": "1000"}},
                                            {"key": "ctxir.upstream_cached_tokens", "value": {"intValue": "100"}},
                                            {"key": "ctxir.real_upstream_cost_usd", "value": {"doubleValue": 0.0024}},
                                            {"key": "ctxir.real_upstream_savings_usd", "value": {"doubleValue": 0.0001}},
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
            assert alert_ev.wait(timeout=3.0), "expected alert webhook on degraded real upstream hit ratio"
            alert = alerts[0]
            assert alert.get("event") == "cache_hit_degraded"
            details = alert.get("details") or {}
            assert details.get("real_upstream") is True
            assert abs(float(details.get("hit_ratio", 1.0)) - 0.10) < 1e-4
    finally:
        sink.shutdown()
        sink.server_close()
        sink_thread.join(timeout=3.0)
