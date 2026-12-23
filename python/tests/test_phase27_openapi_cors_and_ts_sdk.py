"""Phase 27 (v1.6.0) tests: OpenAPI 3.1 contract, optional CORS, & TypeScript SDK parity."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import ctxir
from ctxir import CtxirProxyServer, ProxyConfig


def test_python_proxy_serves_openapi_31_and_optional_cors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ctxir.parse_version_tuple(ctxir.__version__) >= (1, 6, 0)

    monkeypatch.setenv("CTXIR_CORS_ORIGIN", "https://ext.example.com")
    cfg = ProxyConfig.from_env(upstream_base_url="http://127.0.0.1:11434", host="127.0.0.1", port=0)
    assert cfg.cors_allow_origin == "https://ext.example.com"

    with CtxirProxyServer(cfg) as proxy:
        # 1. GET /openapi.json returns valid OpenAPI 3.1.0 with CORS header
        with urllib.request.urlopen(f"{proxy.base_url}/openapi.json", timeout=5) as resp:
            assert resp.headers.get("Access-Control-Allow-Origin") == "https://ext.example.com"
            spec = json.loads(resp.read().decode("utf-8"))
        assert spec["openapi"] == "3.1.0"
        assert spec["info"]["version"] == ctxir.__version__
        assert "/v1/chat/completions" in spec["paths"]
        assert "/v1/responses" in spec["paths"]
        assert "/v1/messages" in spec["paths"]
        assert "/ui/inspect" in spec["paths"]

        # 2. OPTIONS preflight returns 204 No Content with full CORS headers
        opt_req = urllib.request.Request(
            f"{proxy.base_url}/v1/chat/completions",
            headers={"Origin": "https://ext.example.com"},
            method="OPTIONS",
        )
        with urllib.request.urlopen(opt_req, timeout=5) as opt_resp:
            assert int(opt_resp.status) == 204
            assert opt_resp.headers.get("Access-Control-Allow-Origin") == "https://ext.example.com"
            assert "X-Ctxir-Api-Key" in (opt_resp.headers.get("Access-Control-Allow-Headers") or "")
            assert "X-Ctxir-Auto-Healed" in (
                opt_resp.headers.get("Access-Control-Expose-Headers") or ""
            )

        # 3. /health reports cors_enabled: true
        with urllib.request.urlopen(f"{proxy.base_url}/health", timeout=5) as hr:
            health = json.loads(hr.read().decode("utf-8"))
        assert health["cors_enabled"] is True


def test_openapi_docs_parity_and_ts_sdk_cross_language_live_e2e() -> None:
    root = Path(__file__).resolve().parents[2]
    rust_spec = json.loads(
        (root / "crates" / "ctxir-proxy" / "src" / "openapi.json").read_text(encoding="utf-8")
    )
    docs_spec = json.loads((root / "docs" / "openapi.json").read_text(encoding="utf-8"))
    assert rust_spec == docs_spec
    assert rust_spec["info"]["version"] == ctxir.__version__

    ts_pkg = json.loads((root / "sdks" / "ts" / "package.json").read_text(encoding="utf-8"))
    assert ts_pkg["name"] == "@ctxir/sdk"
    assert ts_pkg["version"] == ctxir.__version__
    assert not ts_pkg.get("dependencies"), "TypeScript SDK must keep 0 runtime dependencies"

    # Cross-language E2E: Node 22+/24 TypeScript SDK -> live Python CtxirProxyServer -> stub upstream
    node_bin = shutil.which("node")
    if not node_bin:
        return
    ver_out = subprocess.check_output([node_bin, "--version"], text=True).strip().lstrip("v")
    major = int(ver_out.split(".")[0])
    if major < 22:
        return

    class _StubUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            raw = b'{"choices":[{"message":{"content":"ts-e2e-ok"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubUpstream)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    up_url = f"http://{up_srv.server_address[0]}:{up_srv.server_address[1]}"

    try:
        cfg = ProxyConfig(
            upstream_base_url=up_url,
            host="127.0.0.1",
            port=0,
            proxy_api_key="ts-e2e-key",
            tenant_daily_tokens=500,
            cors_allow_origin="https://product.example.com",
        )
        with CtxirProxyServer(cfg) as proxy:
            sdk_url = (root / "sdks" / "ts" / "src" / "index.ts").as_uri()
            script = f"""
import assert from "node:assert/strict";
import {{ CtxirClient }} from {json.dumps(sdk_url)};
const client = new CtxirClient({{
  baseUrl: {json.dumps(proxy.base_url)},
  proxyApiKey: "ts-e2e-key",
  tenant: "ts-app",
}});
const h = await client.health();
assert.equal(h.cors_enabled, true);
assert.equal(h.proxy_auth_enabled, true);
const spec = await client.openApi();
assert.equal(spec.openapi, "3.1.0");
const res = await client.chatCompletions({{
  model: "gpt-4o",
  messages: [
    {{ role: "system", content: "Rules.\\nrequest_id: req-ts-77" }},
    {{ role: "user", content: "Hello from TS" }}
  ]
}});
assert.equal(res.meta.autoHealed, true);
assert.equal(res.meta.extractedCount, 1);
assert.equal(res.meta.tenantQuota?.limit, 500);
assert.ok((res.meta.tenantQuota?.used ?? 0) > 0);
console.log("TS_E2E_OK");
"""
            proc = subprocess.run(
                [node_bin, "--input-type=module", "-e", script],
                capture_output=True,
                text=True,
                timeout=15,
                check=True,
            )
            assert "TS_E2E_OK" in proc.stdout
    finally:
        up_srv.shutdown()
        up_srv.server_close()
