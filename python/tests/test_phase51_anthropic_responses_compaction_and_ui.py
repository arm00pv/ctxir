"""Phase 51 tests: Anthropic /v1/messages (tool_result) and OpenAI /v1/responses
(function_call_output) parity for PrefixDiffHealer, epoch-pinned tool compaction,
and sticky watermark guard across Python & compiled Rust ctxir-proxy, plus
/ui, ctxir-desk, and @ctxir/sdk telemetry cards.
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

from ctxir.prefix_healer import compact_tool_outputs_checkpoint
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


class _CaptureUpstream:
    def __init__(self) -> None:
        self.received: list[tuple[str, dict[str, Any]]] = []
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
                    parent.received.append((self.path, body))
                if self.path.endswith("/messages"):
                    resp_obj = {
                        "id": "msg_p51",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "ok"}],
                        "usage": {
                            "input_tokens": 50,
                            "cache_read_input_tokens": 350,
                            "output_tokens": 8,
                        },
                    }
                else:
                    resp_obj = {
                        "id": "resp_p51",
                        "output": [{"type": "message", "role": "assistant", "content": "ok"}],
                        "usage": {
                            "input_tokens": 400,
                            "input_tokens_details": {"cached_tokens": 320},
                            "output_tokens": 8,
                        },
                    }
                raw_out = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw_out)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


def test_compact_tool_outputs_handles_anthropic_and_responses_blocks() -> None:
    big_log = "TOP_MARKER\n" + ("verbose diagnostic line\n" * 60) + "BOTTOM_MARKER"

    # Anthropic tool_result with string content + list text content
    ant_msgs = [
        {"role": "user", "content": "Start"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "run", "input": {}}]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "is_error": False, "content": big_log}
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tu_2",
                    "content": [{"type": "text", "text": big_log}],
                }
            ],
        },
        {"role": "assistant", "content": "Step 1 done"},
        {"role": "user", "content": "Step 2"},
        {"role": "assistant", "content": "Step 2 done"},
        {"role": "user", "content": "Final"},
    ]
    out_ant, cnt_ant, saved_ant = compact_tool_outputs_checkpoint(ant_msgs, max_tool_chars=300)
    assert cnt_ant == 2 and saved_ant > 2000
    b1 = out_ant[2]["content"][0]
    assert b1["tool_use_id"] == "tu_1" and b1["is_error"] is False
    assert "[ctxir:compacted " in b1["content"]
    assert "TOP_MARKER" in b1["content"] and "BOTTOM_MARKER" in b1["content"]
    b2 = out_ant[3]["content"][0]["content"][0]
    assert "[ctxir:compacted " in b2["text"]

    # OpenAI Responses function_call_output
    resp_items = [
        {"role": "user", "content": "Run build"},
        {"type": "function_call", "call_id": "fc_1", "name": "build", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "fc_1", "output": big_log},
        {"role": "assistant", "content": "Built"},
        {"role": "user", "content": "Check"},
        {"role": "assistant", "content": "Checked"},
        {"role": "user", "content": "Lint"},
        {"role": "assistant", "content": "Clean"},
    ]
    out_r, cnt_r, saved_r = compact_tool_outputs_checkpoint(resp_items, max_tool_chars=300)
    assert cnt_r == 1 and saved_r > 1000
    assert out_r[2]["call_id"] == "fc_1"
    assert "[ctxir:compacted " in out_r[2]["output"]


def _exercise_anthropic_and_responses_parity(base_url: str, upstream: _CaptureUpstream) -> None:
    static_sys = "\n".join(
        [
            "You are a senior systems security reviewer.",
            "Rule 1: Preserve all tool_use and tool_result identifiers verbatim.",
            "Rule 2: Keep deterministic prompt prefix ordering across turns.",
            "Rule 3: Report concrete file and line citations.",
            "Rule 4: Never invent unverified claims.",
            "Rule 5: Keep answers concise.",
        ]
    )

    # 1. Anthropic /v1/messages: zero-regex PrefixDiffHealer + tool_result epoch compaction
    ant_aff: list[str] = []
    ant_sys_sent: list[Any] = []
    for turn in (1, 2, 3):
        sys_txt = f"{static_sys}\nReview round {turn} of 10\nOpen PR queue: {turn} items"
        code, hdrs, _ = _http_json(
            f"{base_url}/v1/messages",
            method="POST",
            payload={
                "model": "claude-sonnet-4-5",
                "max_tokens": 128,
                "system": sys_txt,
                "messages": [{"role": "user", "content": f"Audit step {turn}"}],
            },
        )
        assert code == 200
        ant_aff.append(hdrs["x-ctxir-affinity-key"])
        _, sent_body = upstream.received[-1]
        ant_sys_sent.append(sent_body.get("system"))
        if turn >= 2:
            assert hdrs.get("x-ctxir-diff-healed-lines") == "2"
            assert hdrs.get("x-ctxir-auto-healed") == "true"
            assert f"Review round {turn} of 10" not in json.dumps(sent_body.get("system"))
            assert f"Review round {turn} of 10" in json.dumps(sent_body.get("messages"))
    assert ant_sys_sent[1] == ant_sys_sent[2]
    assert ant_aff[1] == ant_aff[2]

    big_log = "ANT_HEAD\n" + ("compiler warning check ok\n" * 70) + "ANT_TAIL"
    ant_tool_msgs = [
        {"role": "user", "content": "Run checks"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_9", "name": "check", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_9", "content": big_log}]},
        {"role": "assistant", "content": "Checks passed"},
        {"role": "user", "content": "Run lint"},
        {"role": "assistant", "content": "Lint passed"},
        {"role": "user", "content": "Run tests"},
        {"role": "assistant", "content": "Tests passed"},
        {"role": "user", "content": "Summarize"},
    ]
    code, hdrs, _ = _http_json(
        f"{base_url}/v1/messages",
        method="POST",
        payload={
            "model": "claude-sonnet-4-5",
            "max_tokens": 128,
            "system": "Static Anthropic tool-compaction system.",
            "messages": ant_tool_msgs,
        },
    )
    assert code == 200
    assert hdrs.get("x-ctxir-compacted-tools") == "1"
    _, sent_ant = upstream.received[-1]
    tr_block = sent_ant["messages"][2]["content"][0]
    assert tr_block["tool_use_id"] == "tu_9"
    assert "[ctxir:compacted " in tr_block["content"]
    assert "ANT_HEAD" in tr_block["content"] and "ANT_TAIL" in tr_block["content"]

    # 2. OpenAI /v1/responses: zero-regex PrefixDiffHealer + function_call_output compaction
    resp_aff: list[str] = []
    resp_inst_sent: list[Any] = []
    for turn in (1, 2, 3):
        inst_txt = f"{static_sys}\nCodex step {turn} of 8\nWorkspace dirty files: {turn}"
        code, hdrs, _ = _http_json(
            f"{base_url}/v1/responses",
            method="POST",
            payload={
                "model": "gpt-5-mini",
                "instructions": inst_txt,
                "input": f"Inspect target {turn}",
            },
        )
        assert code == 200
        resp_aff.append(hdrs["x-ctxir-affinity-key"])
        _, sent_body = upstream.received[-1]
        resp_inst_sent.append(sent_body.get("instructions"))
        if turn >= 2:
            assert hdrs.get("x-ctxir-diff-healed-lines") == "2"
            assert hdrs.get("x-ctxir-auto-healed") == "true"
            assert f"Codex step {turn} of 8" not in str(sent_body.get("instructions"))
            assert f"Codex step {turn} of 8" in json.dumps(sent_body.get("input"))
    assert resp_inst_sent[1] == resp_inst_sent[2]
    assert resp_aff[1] == resp_aff[2]

    resp_tool_items = [
        {"role": "user", "content": "Run cargo test"},
        {"type": "function_call", "call_id": "fc_42", "name": "shell", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "fc_42", "output": big_log},
        {"role": "assistant", "content": "Done 1"},
        {"role": "user", "content": "Next"},
        {"role": "assistant", "content": "Done 2"},
        {"role": "user", "content": "Verify"},
        {"role": "assistant", "content": "Done 3"},
        {"role": "user", "content": "Ship"},
    ]
    code, hdrs, _ = _http_json(
        f"{base_url}/v1/responses",
        method="POST",
        payload={
            "model": "gpt-5-mini",
            "instructions": "Static Responses compaction instructions.",
            "input": resp_tool_items,
        },
    )
    assert code == 200
    assert hdrs.get("x-ctxir-compacted-tools") == "1"
    _, sent_resp = upstream.received[-1]
    assert sent_resp["input"][1]["type"] == "function_call"
    assert sent_resp["input"][2]["call_id"] == "fc_42"
    assert "[ctxir:compacted " in sent_resp["input"][2]["output"]

    # 3. Verify /ui exposes Phase 49-50 active prefix intelligence KPIs
    code, ui_html = _http_text(f"{base_url}/ui")
    assert code == 200
    for token in (
        "diff_healed_lines_total",
        "compacted_tool_outputs_total",
        "avg_ttft_ms",
        "prefix_queue_reordered_total",
    ):
        assert token in ui_html


def test_rust_and_python_parity_anthropic_responses_compaction_and_ui() -> None:
    up_py = _CaptureUpstream()
    try:
        cfg = ProxyConfig(
            host="127.0.0.1",
            port=0,
            upstream_base_url=up_py.base_url,
            auto_diff_heal=True,
            compact_tool_chars=300,
        )
        with CtxirProxyServer(cfg) as py_proxy:
            _exercise_anthropic_and_responses_parity(py_proxy.base_url, up_py)
    finally:
        up_py.close()

    rust_bin = _resolve_rust_proxy_bin()
    if rust_bin is None:
        pytest.skip("ctxir-proxy Rust binary not available")

    up_rs = _CaptureUpstream()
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
        _exercise_anthropic_and_responses_parity(base_url, up_rs)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        up_rs.close()


def test_desk_and_ts_sdk_surface_active_prefix_intelligence_fields() -> None:
    desk_html = (REPO_ROOT / "apps" / "ctxir-desk" / "ui" / "index.html").read_text(encoding="utf-8")
    desk_js = (REPO_ROOT / "apps" / "ctxir-desk" / "ui" / "app.js").read_text(encoding="utf-8")
    for elem in ("kpi-diff", "kpi-compact", "kpi-ttft", "kpi-queue"):
        assert elem in desk_html and elem in desk_js

    ts_types = (REPO_ROOT / "sdks" / "ts" / "src" / "types.ts").read_text(encoding="utf-8")
    ts_client = (REPO_ROOT / "sdks" / "ts" / "src" / "client.ts").read_text(encoding="utf-8")
    for field in (
        "diff_healed_lines_total",
        "compacted_tool_outputs_total",
        "prefix_queue_reordered_total",
        "avg_ttft_ms",
        "diffHealedLines",
        "compactedTools",
        "queueReordered",
    ):
        assert field in ts_types
    for hdr in ("x-ctxir-diff-healed-lines", "x-ctxir-compacted-tools", "x-ctxir-queue-reordered"):
        assert hdr in ts_client
