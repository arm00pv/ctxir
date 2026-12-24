"""Phase 47: Real Upstream USD Cost Reconciliation, Real-vs-Sim Dashboard UI, & v1.16.0 Manifest Sync."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import ctxir
from ctxir import CtxirProxyServer, ProxyConfig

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
) -> tuple[int, dict[str, str], bytes]:
    hdrs: dict[str, str] = {}
    data = json.dumps(body).encode("utf-8") if body is not None else None
    if data is not None:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


def test_real_upstream_usd_reconciliation_and_dashboard_real_vs_sim_parity(tmp_path: Path) -> None:
    rust_bin = _resolve_rust_proxy_bin()
    if rust_bin is None:
        pytest.skip("compiled ctxir-proxy binary and cargo not available")

    policy_path = tmp_path / "reconcile_policy.json"
    # $10/1M input, $1/1M cached -> 200 uncached + 800 cached = $0.002 + $0.0008 = $0.0028 cost,
    # savings = 800 * ($10 - $1) / 1e6 = $0.0072!
    policy_path.write_text(
        json.dumps(
            {
                "model_pricing": {
                    "reconcile-model": {
                        "input_per_million_usd": 10.0,
                        "cached_input_per_million_usd": 1.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    class _StubUsage(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length) if length > 0 else b"{}"
            body = json.dumps(
                {
                    "id": "cmpl-rec",
                    "object": "chat.completion",
                    "model": "reconcile-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 5,
                        "prompt_tokens_details": {"cached_tokens": 800},
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _StubUsage)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    up_url = f"http://127.0.0.1:{up.server_address[1]}"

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
                "--policy-file",
                str(policy_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            for _ in range(80):
                try:
                    if _http_call("GET", f"{rs_url}/health")[0] == 200:
                        break
                except Exception:
                    time.sleep(0.05)

            with CtxirProxyServer(
                ProxyConfig(
                    upstream_base_url=up_url,
                    host="127.0.0.1",
                    port=0,
                    policy_file=str(policy_path),
                )
            ) as py_proxy:
                for label, base in (("rust", rs_url), ("python", py_proxy.base_url)):
                    st_ui, _, raw_ui = _http_call("GET", f"{base}/ui")
                    assert st_ui == 200, label
                    ui_html = raw_ui.decode("utf-8")
                    assert "real_upstream_cache_hit_ratio" in ui_html, label
                    assert "Real Upstream KV-Cache Hit" in ui_html, label

                    st, _, _ = _http_call(
                        "POST",
                        f"{base}/v1/chat/completions",
                        body={"model": "reconcile-model", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    assert st == 200, label

                    _, _, m_raw = _http_call("GET", f"{base}/metrics")
                    m = json.loads(m_raw)
                    assert abs(m["real_upstream_cache_hit_ratio"] - 0.8) < 1e-6, f"{label}: {m}"
                    assert abs(m["real_upstream_cost_usd_today"] - 0.0028) < 1e-6, f"{label}: {m}"
                    assert abs(m["real_upstream_savings_usd_today"] - 0.0072) < 1e-6, f"{label}: {m}"

                    _, _, prom_raw = _http_call("GET", f"{base}/metrics/prometheus")
                    prom = prom_raw.decode("utf-8")
                    assert "ctxir_proxy_real_upstream_cost_usd_today 0.002800" in prom, label
                    assert "ctxir_proxy_real_upstream_savings_usd_today 0.007200" in prom, label
        finally:
            rs_proc.terminate()
            try:
                rs_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                rs_proc.kill()
    finally:
        up.shutdown()
        up.server_close()


def test_v1160_release_manifests_and_desk_real_metrics_in_sync() -> None:
    expected = ctxir.__version__
    assert expected >= "1.16.0"

    assert f'version = "{expected}"' in (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    assert f'version = "{expected}"' in (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{expected}"' in (REPO_ROOT / "crates" / "ctxir-cli" / "Cargo.toml").read_text(encoding="utf-8")
    assert f'version = "{expected}"' in (REPO_ROOT / "crates" / "ctxir-proxy" / "Cargo.toml").read_text(encoding="utf-8")
    assert json.loads((REPO_ROOT / "sdks" / "ts" / "package.json").read_text(encoding="utf-8"))["version"] == expected
    assert json.loads((REPO_ROOT / "extensions" / "vscode" / "package.json").read_text(encoding="utf-8"))["version"] == expected
    assert json.loads((REPO_ROOT / "apps" / "ctxir-desk" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))["version"] == expected
    assert f"version: {expected}" in (REPO_ROOT / "charts" / "ctxir-proxy" / "Chart.yaml").read_text(encoding="utf-8")
    assert json.loads((REPO_ROOT / "docs" / "openapi.json").read_text(encoding="utf-8"))["info"]["version"] == expected
    assert json.loads((REPO_ROOT / "crates" / "ctxir-proxy" / "src" / "openapi.json").read_text(encoding="utf-8"))["info"]["version"] == expected

    desk_js = (REPO_ROOT / "apps" / "ctxir-desk" / "ui" / "app.js").read_text(encoding="utf-8")
    assert "real_upstream_cache_hit_ratio" in desk_js
    assert "real_upstream_cost_usd_today" in desk_js
