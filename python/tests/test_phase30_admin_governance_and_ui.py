"""Phase 30 (v1.9.0) tests: Admin governance APIs (/admin/policy, /admin/tenants) & Web UI panel."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import ctxir
from ctxir import CtxirProxyServer, ProxyConfig
from ctxir.ui import _EMBEDDED_DASHBOARD_HTML, get_dashboard_html


def test_python_proxy_admin_governance_apis_and_ts_sdk_e2e(tmp_path: Path) -> None:
    assert ctxir.parse_version_tuple(ctxir.__version__) >= (1, 9, 0)

    class _StubUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            raw = b'{"choices":[{"message":{"content":"gov-ok"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubUpstream)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    up_url = f"http://{up_srv.server_address[0]}:{up_srv.server_address[1]}"

    policy_file = tmp_path / "policy.json"
    policy_file.write_text(
        json.dumps(
            {
                "default": {
                    "rpm": 60,
                    "burst": 10,
                    "daily_tokens": 1000,
                    "allowed_models": ["gpt-4o-mini"],
                },
                "tenants": {
                    "enterprise": {
                        "rpm": 600,
                        "daily_tokens": 50000,
                        "allowed_models": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = ProxyConfig(
        upstream_base_url=up_url,
        host="127.0.0.1",
        port=0,
        proxy_api_key="gov-py-secret-30",
        policy_file=str(policy_file),
        webhook_secret="whsec_never_leak_30",
        cors_allow_origin="https://console.example.com",
    )

    try:
        with CtxirProxyServer(cfg) as proxy:
            # 1. Both admin endpoints require auth when proxy_api_key is configured
            for ep in ("/admin/policy", "/admin/tenants"):
                with pytest.raises(urllib.error.HTTPError) as exc:
                    urllib.request.urlopen(f"{proxy.base_url}{ep}", timeout=5)
                assert exc.value.code == 401

            # 2. Send one LLM request as `starter` tenant (inherits default tier)
            req = urllib.request.Request(
                f"{proxy.base_url}/v1/chat/completions",
                data=json.dumps(
                    {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Ctxir-Api-Key": "gov-py-secret-30",
                    "X-Ctxir-Tenant": "starter",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                assert int(r.status) == 200

            # 3. Authenticated GET /admin/policy returns sanitized active tiers with CORS & zero secret leak
            pol_req = urllib.request.Request(
                f"{proxy.base_url}/admin/policy",
                headers={"X-Ctxir-Api-Key": "gov-py-secret-30"},
                method="GET",
            )
            with urllib.request.urlopen(pol_req, timeout=5) as pr:
                assert pr.headers.get("Access-Control-Allow-Origin") == "https://console.example.com"
                pol_raw = pr.read().decode("utf-8")
                pol = json.loads(pol_raw)
            assert "gov-py-secret-30" not in pol_raw
            assert "whsec_never_leak_30" not in pol_raw
            assert pol["policy_loaded"] is True
            assert pol["default"]["daily_tokens"] == 1000
            assert pol["tenants"]["enterprise"]["daily_tokens"] == 50000

            # 4. Authenticated GET /admin/tenants returns merged policy + active metered tenants
            ten_req = urllib.request.Request(
                f"{proxy.base_url}/admin/tenants",
                headers={"X-Ctxir-Api-Key": "gov-py-secret-30"},
                method="GET",
            )
            with urllib.request.urlopen(ten_req, timeout=5) as tr:
                ten = json.loads(tr.read().decode("utf-8"))
            assert ten["tenant_count"] == 2
            by_id = {row["tenant"]: row for row in ten["tenants"]}
            assert by_id["enterprise"]["tokens_used_today"] == 0
            assert by_id["enterprise"]["daily_tokens_limit"] == 50000
            assert by_id["starter"]["tokens_used_today"] > 0
            assert by_id["starter"]["daily_tokens_limit"] == 1000
            assert by_id["starter"]["quota_utilization_ratio"] > 0.0

            # 5. Cross-language Node 24 @ctxir/sdk client.getPolicy() + client.getTenants()
            node_bin = shutil.which("node")
            if node_bin and int(
                subprocess.check_output([node_bin, "--version"], text=True)
                .strip()
                .lstrip("v")
                .split(".")[0]
            ) >= 22:
                root = Path(__file__).resolve().parents[2]
                sdk_url = (root / "sdks" / "ts" / "src" / "index.ts").as_uri()
                script = f"""
import assert from "node:assert/strict";
import {{ CtxirClient }} from {json.dumps(sdk_url)};
const client = new CtxirClient({{
  baseUrl: {json.dumps(proxy.base_url)},
  proxyApiKey: "gov-py-secret-30",
}});
const pol = await client.getPolicy();
assert.equal(pol.policy_loaded, true);
assert.equal(pol.tenants.enterprise?.daily_tokens, 50000);
const tenants = await client.getTenants();
assert.equal(tenants.tenant_count, 2);
const starter = tenants.tenants.find((t) => t.tenant === "starter");
assert.ok(starter && starter.tokens_used_today > 0);
console.log("TS_GOV_OK");
"""
                proc = subprocess.run(
                    [node_bin, "--input-type=module", "-e", script],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=True,
                )
                assert "TS_GOV_OK" in proc.stdout

            # 6. Built-in /ui dashboard serves the live Tenant Governance panel
            with urllib.request.urlopen(f"{proxy.base_url}/ui", timeout=5) as ur:
                html = ur.read().decode("utf-8")
            for required_id in (
                'id="governance-section"',
                'id="admin-key-input"',
                'id="reload-policy-btn"',
                'id="tenants-body"',
                "/admin/tenants",
                "/admin/policy/reload",
            ):
                assert required_id in html
                assert required_id in _EMBEDDED_DASHBOARD_HTML
                assert required_id in get_dashboard_html()
    finally:
        up_srv.shutdown()
        up_srv.server_close()
