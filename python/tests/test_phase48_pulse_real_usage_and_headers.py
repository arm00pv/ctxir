"""Phase 48: Real Upstream Response Headers, Full OTLP FinOps Propagation into ctxir-pulse, & v1.16.0 Packaging."""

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

from ctxir import CtxirProxyServer, CtxirPulseServer, ProxyConfig, PulseConfig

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


def test_real_upstream_headers_and_full_otlp_finops_propagation_into_pulse(tmp_path: Path) -> None:
    """Verify both compiled Rust ctxir-proxy binary and Python CtxirProxyServer:
      1. Emit X-Ctxir-Upstream-Prompt-Tokens and X-Ctxir-Upstream-Cached-Tokens headers.
      2. Export tenant, simulated AND real upstream tokens/cost/savings over OTLP into live CtxirPulseServer.
      3. Aggregate fleet-wide real upstream hit ratio & reconciled USD savings in Pulse /api/summary & Prometheus.
    """
    rust_bin = _resolve_rust_proxy_bin()
    if rust_bin is None:
        pytest.skip("compiled ctxir-proxy binary and cargo not available")

    pol_path = tmp_path / "p48_policy.json"
    pol_path.write_text(
        json.dumps(
            {
                "model_pricing": {
                    "pulse-model": {
                        "input_per_million_usd": 10.0,
                        "cached_input_per_million_usd": 1.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    class _UsageUpstream(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length) if length > 0 else b"{}"
            body = json.dumps(
                {
                    "id": "cmpl-p48",
                    "object": "chat.completion",
                    "model": "pulse-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 4,
                        "prompt_tokens_details": {"cached_tokens": 850},
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _UsageUpstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    up_url = f"http://127.0.0.1:{up.server_address[1]}"

    try:
        with CtxirPulseServer(PulseConfig(host="127.0.0.1", port=0, db_path=":memory:")) as pulse:
            # 1. Python proxy -> Pulse OTLP
            with CtxirProxyServer(
                ProxyConfig(
                    upstream_base_url=up_url,
                    host="127.0.0.1",
                    port=0,
                    policy_file=str(pol_path),
                    otlp_endpoint=f"{pulse.base_url}/ingest/otlp",
                    otlp_service_name="cluster-python",
                )
            ) as py_proxy:
                st_py, h_py, _ = _http_call(
                    "POST",
                    f"{py_proxy.base_url}/v1/chat/completions",
                    headers={"X-Ctxir-Tenant": "acme-py"},
                    body={
                        "model": "pulse-model",
                        "messages": [
                            {"role": "system", "content": "System spec.\nRequest ID: p48-py"},
                            {"role": "user", "content": "Hello"},
                        ],
                    },
                )
                assert st_py == 200
                assert h_py.get("x-ctxir-upstream-prompt-tokens") == "1000"
                assert h_py.get("x-ctxir-upstream-cached-tokens") == "850"

            # 2. Native Rust ctxir-proxy binary -> Pulse OTLP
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
                    str(pol_path),
                    "--otlp-endpoint",
                    f"{pulse.base_url}/ingest/otlp",
                    "--otlp-service-name",
                    "cluster-rust",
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

                st_rs, h_rs, _ = _http_call(
                    "POST",
                    f"{rs_url}/v1/chat/completions",
                    headers={"X-Ctxir-Tenant": "acme-rs"},
                    body={
                        "model": "pulse-model",
                        "messages": [
                            {"role": "system", "content": "System spec.\nRequest ID: p48-rs"},
                            {"role": "user", "content": "Hello"},
                        ],
                    },
                )
                assert st_rs == 200
                assert h_rs.get("x-ctxir-upstream-prompt-tokens") == "1000"
                assert h_rs.get("x-ctxir-upstream-cached-tokens") == "850"

                # Wait for async OTLP spans from BOTH proxies
                summary: dict[str, Any] = {}
                for _ in range(40):
                    _, _, raw_s = _http_call("GET", f"{pulse.base_url}/api/summary")
                    summary = json.loads(raw_s)
                    if summary.get("total_events", 0) >= 2:
                        break
                    time.sleep(0.1)
            finally:
                rs_proc.terminate()
                try:
                    rs_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    rs_proc.kill()

            # Verify Pulse accurately ingested BOTH tenants & BOTH real upstream token/USD totals!
            assert summary["total_events"] == 2, summary
            assert summary["total_input_tokens"] > 0, summary
            assert summary["real_upstream_prompt_tokens"] == 2000, summary
            assert summary["real_upstream_cached_tokens"] == 1700, summary
            assert abs(summary["real_upstream_hit_ratio"] - 0.85) < 1e-6, summary
            # 2 requests * (150*$10 + 850*$1)/1e6 = 2 * $0.00235 = $0.0047 cost
            # 2 requests * (850*$9)/1e6 = 2 * $0.00765 = $0.0153 savings
            assert abs(summary["real_upstream_cost_usd"] - 0.0047) < 1e-6, summary
            assert abs(summary["real_upstream_savings_usd"] - 0.0153) < 1e-6, summary
            tenants = {t["tenant"] for t in summary["tenants"]}
            assert {"acme-py", "acme-rs"}.issubset(tenants), summary

            _, _, prom_raw = _http_call("GET", f"{pulse.base_url}/metrics/prometheus")
            prom = prom_raw.decode("utf-8")
            assert "ctxir_pulse_real_upstream_hit_ratio 0.850000" in prom
            assert "ctxir_pulse_real_upstream_cost_usd 0.004700" in prom
            assert "ctxir_pulse_real_upstream_savings_usd 0.015300" in prom
    finally:
        up.shutdown()
        up.server_close()


def test_packaging_manifests_synced_to_v1160() -> None:
    from ctxir import __version__ as live_ver

    hb = (REPO_ROOT / "packaging" / "homebrew" / "ctxir.rb").read_text(encoding="utf-8")
    sc = json.loads((REPO_ROOT / "packaging" / "scoop" / "ctxir.json").read_text(encoding="utf-8"))
    wg = (REPO_ROOT / "packaging" / "winget" / "arm00pv.ctxir.yaml").read_text(encoding="utf-8")
    aur = (REPO_ROOT / "packaging" / "aur" / "PKGBUILD").read_text(encoding="utf-8")
    assert f'version "{live_ver}"' in hb
    assert sc["version"] == live_ver
    assert f"PackageVersion: {live_ver}" in wg
    assert f"pkgver={live_ver}" in aur
