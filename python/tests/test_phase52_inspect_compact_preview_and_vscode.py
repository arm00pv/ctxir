"""Phase 52 tests: interactive compaction preview in POST /ui/inspect across
Python & compiled Rust ctxir-proxy, /ui playground toggle, and ctxir-vscode
Active Prefix Intelligence telemetry upgrades.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest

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
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def _http_text(url: str) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return int(resp.status), resp.read().decode("utf-8")


def _exercise_inspect_compact_preview(base_url: str) -> None:
    big_log = "BUILD_HEADER\n" + ("compiling module step ok\n" * 60) + "BUILD_FOOTER"
    chat_body = {
        "model": "qwen3.5:4b-32k",
        "messages": [
            {"role": "system", "content": "Static system.\nrequest_id: req-p52"},
            {"role": "user", "content": "Build"},
            {"role": "tool", "tool_call_id": "tc-1", "content": big_log},
            {"role": "assistant", "content": "Done 1"},
            {"role": "user", "content": "Lint"},
            {"role": "assistant", "content": "Done 2"},
            {"role": "user", "content": "Test"},
            {"role": "assistant", "content": "Done 3"},
            {"role": "user", "content": "Summary"},
        ],
    }

    # 1. Default inspect (compaction disabled on proxy) -> 0 compacted tools
    code, res_off = _http_json(
        f"{base_url}/ui/inspect",
        method="POST",
        payload={"path": "/v1/chat/completions", "body": chat_body},
    )
    assert code == 200
    assert res_off["auto_healed"] is True
    assert res_off["compacted_tools_count"] == 0
    assert res_off["compacted_chars_saved"] == 0
    assert res_off["healed_payload"]["messages"][2]["content"] == big_log

    # 2. Preview with compact_preview: true -> compacts at 400 chars without mutating proxy config
    code, res_on = _http_json(
        f"{base_url}/ui/inspect",
        method="POST",
        payload={"path": "/v1/chat/completions", "compact_preview": True, "body": chat_body},
    )
    assert code == 200
    assert res_on["compacted_tools_count"] == 1
    assert res_on["compacted_chars_saved"] > 800
    comp_txt = res_on["healed_payload"]["messages"][2]["content"]
    assert "[ctxir:compacted " in comp_txt
    assert "BUILD_HEADER" in comp_txt and "BUILD_FOOTER" in comp_txt

    # 3. Verify /ui exposes the interactive compaction preview toggle
    code, html = _http_text(f"{base_url}/ui")
    assert code == 200
    assert "inspect-compact" in html
    assert "compact_preview" in html


def test_rust_and_python_parity_ui_inspect_compaction_preview() -> None:
    with CtxirProxyServer(ProxyConfig(host="127.0.0.1", port=0)) as py_proxy:
        _exercise_inspect_compact_preview(py_proxy.base_url)

    rust_bin = _resolve_rust_proxy_bin()
    if rust_bin is None:
        pytest.skip("ctxir-proxy Rust binary not available")

    port = _pick_free_port()
    proc = subprocess.Popen(
        [str(rust_bin), "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 10.0
        while time.time() < deadline:
            try:
                code, _ = _http_json(f"{base_url}/health")
                if code == 200:
                    break
            except Exception:
                time.sleep(0.05)
        else:
            raise AssertionError("ctxir-proxy Rust binary failed to become healthy")
        _exercise_inspect_compact_preview(base_url)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_vscode_extension_surfaces_ttft_diff_healed_and_compaction_telemetry() -> None:
    svc_ts = (REPO_ROOT / "extensions" / "vscode" / "src" / "proxyService.ts").read_text(encoding="utf-8")
    ext_ts = (REPO_ROOT / "extensions" / "vscode" / "src" / "extension.ts").read_text(encoding="utf-8")
    for tok in (
        "diff_healed_lines_total",
        "compacted_tool_outputs_total",
        "prefix_queue_reordered_total",
        "avg_ttft_ms",
        "compacted_tools_count",
    ):
        assert tok in svc_ts
    assert "Diff-Healed / Compacted" in ext_ts
    assert "Avg TTFT / Queue Coalesced" in ext_ts
