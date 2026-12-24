"""Phase 31 (v1.10.0) tests: Per-tenant USD cost & KV-cache savings attribution."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import ctxir
from ctxir import CtxirProxyServer, ProxyConfig


def test_python_proxy_attributes_per_tenant_usd_cost_and_cache_savings(tmp_path: Path) -> None:
    assert ctxir.parse_version_tuple(ctxir.__version__) >= (1, 10, 0)

    class _StubUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            raw = b'{"choices":[{"message":{"content":"finops-ok"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubUpstream)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    up_url = f"http://{up_srv.server_address[0]}:{up_srv.server_address[1]}"

    state_file = tmp_path / "finops-state.json"
    cfg = ProxyConfig(
        upstream_base_url=up_url,
        host="127.0.0.1",
        port=0,
        state_file=str(state_file),
    )

    long_sys = "You are a deterministic enterprise cloud infrastructure assistant. " * 12

    try:
        with CtxirProxyServer(cfg) as proxy:
            turn_headers: list[dict[str, str]] = []
            for idx in (1, 2):
                req = urllib.request.Request(
                    f"{proxy.base_url}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": "gpt-4o",
                            "messages": [
                                {"role": "system", "content": f"{long_sys}\nrequest_id: req-fin-{idx}"},
                                {"role": "user", "content": f"Turn {idx} status check."},
                            ],
                        }
                    ).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Ctxir-Tenant": "acme-finops",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    assert int(resp.status) == 200
                    turn_headers.append({k.lower(): v for k, v in resp.headers.items()})

            # Turn 1 has positive cost; Turn 2 achieves warm KV-cache hit & positive USD savings!
            assert float(turn_headers[0]["x-ctxir-est-cost-usd"]) > 0.0
            assert float(turn_headers[1]["x-ctxir-est-savings-usd"]) > 0.0

            with urllib.request.urlopen(f"{proxy.base_url}/admin/tenants", timeout=5) as tr:
                ten = json.loads(tr.read().decode("utf-8"))
            assert ten["tenant_count"] == 1
            row = ten["tenants"][0]
            assert row["tenant"] == "acme-finops"
            cost = row["estimated_cost_usd_today"]
            saved = row["estimated_savings_usd_today"]
            assert cost > 0.0
            assert saved > 0.0
            assert ten["total_estimated_cost_usd_today"] == cost
            assert ten["total_estimated_savings_usd_today"] == saved

            with urllib.request.urlopen(f"{proxy.base_url}/metrics/prometheus", timeout=5) as pr:
                prom = pr.read().decode("utf-8")
            assert "ctxir_proxy_total_cost_usd_today " in prom
            assert "ctxir_proxy_total_savings_usd_today " in prom
            assert 'ctxir_proxy_tenant_cost_usd_today{tenant="acme-finops"}' in prom
            assert 'ctxir_proxy_tenant_savings_usd_today{tenant="acme-finops"}' in prom

            # Cross-language Node 24 @ctxir/sdk verifies meta.estimatedCostUsd / estimatedSavingsUsd + getTenants()
            node_bin = shutil.which("node")
            if node_bin and int(
                subprocess.check_output([node_bin, "--version"], text=True)
                .strip()
                .lstrip("v")
                .split(".")[0]
            ) >= 22:
                root = Path(__file__).resolve().parents[2]
                sdk_url = (root / "sdks" / "ts" / "src" / "index.ts").as_uri()
                ts_sys = f"{long_sys}\nrequest_id: req-fin-3"
                script = f"""
import assert from "node:assert/strict";
import {{ CtxirClient }} from {json.dumps(sdk_url)};
const client = new CtxirClient({{
  baseUrl: {json.dumps(proxy.base_url)},
  tenant: "acme-finops",
}});
const r = await client.chatCompletions({{
  model: "gpt-4o",
  messages: [
    {{ role: "system", content: {json.dumps(ts_sys)} }},
    {{ role: "user", content: "Turn 3 from TS" }},
  ],
}});
assert.ok((r.meta.estimatedCostUsd ?? 0) > 0);
assert.ok((r.meta.estimatedSavingsUsd ?? 0) > 0);
const t = await client.getTenants();
assert.ok((t.total_estimated_savings_usd_today ?? 0) > 0);
console.log("TS_FINOPS_OK");
"""
                proc = subprocess.run(
                    [node_bin, "--input-type=module", "-e", script],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=True,
                )
                assert "TS_FINOPS_OK" in proc.stdout

            with urllib.request.urlopen(f"{proxy.base_url}/admin/tenants", timeout=5) as tr_end:
                ten_end = json.loads(tr_end.read().decode("utf-8"))
            final_cost = ten_end["tenants"][0]["estimated_cost_usd_today"]
            final_saved = ten_end["tenants"][0]["estimated_savings_usd_today"]

        # Restart brand-new proxy pointing at the same state_file -> USD cost & savings restored!
        with CtxirProxyServer(cfg) as proxy2:
            with urllib.request.urlopen(f"{proxy2.base_url}/admin/tenants", timeout=5) as tr2:
                ten2 = json.loads(tr2.read().decode("utf-8"))
            assert ten2["tenants"][0]["estimated_cost_usd_today"] == final_cost
            assert ten2["tenants"][0]["estimated_savings_usd_today"] == final_saved
    finally:
        up_srv.shutdown()
        up_srv.server_close()
