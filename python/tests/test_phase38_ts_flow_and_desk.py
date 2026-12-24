"""Phase 38 tests: TypeScript PrefixFlow live proxy E2E & ctxir-desk Tauri/Flatpak scaffold."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ctxir import CtxirProxyServer, ProxyConfig


def test_ts_prefix_flow_live_proxy_e2e() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        return
    major = int(subprocess.check_output([node_bin, "--version"], text=True).strip().lstrip("v").split(".")[0])
    if major < 22:
        return

    class _StubUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            last_msg = body["messages"][-1]["content"]
            resp = json.dumps(
                {
                    "id": "chatcmpl-ts-flow",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": f"OK:{last_msg[:24]}"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 12, "total_tokens": 1212},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _StubUpstream)
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()

    try:
        up_url = f"http://127.0.0.1:{upstream.server_address[1]}"
        cfg = ProxyConfig(
            upstream_base_url=up_url,
            host="127.0.0.1",
            port=0,
            pricing_profile="anthropic",
        )
        root = Path(__file__).resolve().parents[2]
        sdk_url = (root / "sdks" / "ts" / "src" / "index.ts").as_uri()
        with CtxirProxyServer(cfg) as proxy:
            script = f"""
import assert from "node:assert/strict";
import {{ CtxirClient, PrefixFlow }} from {json.dumps(sdk_url)};

const client = new CtxirClient({{ baseUrl: {json.dumps(proxy.base_url)} }});
const flow = new PrefixFlow({{
  rootSystemPrompt: "You are a fleet architect. ".repeat(140),
  defaultClient: client,
  defaultModel: "claude-sonnet-4",
  tenantId: "ts-flow-e2e",
}})
  .addAgent({{ name: "sec", rolePrompt: "Security check" }})
  .addAgent({{ name: "cost", rolePrompt: "FinOps check" }})
  .addParallel({{ name: "fanout", agents: ["sec", "cost"], nextAgent: "summary" }})
  .addAgent({{ name: "summary", rolePrompt: "Final summary", nextAgent: null }});

const res = await flow.run("fanout", "Verify release v1.13.0");
assert.equal(res.allRootPrefixesPreserved, true);
assert.equal(res.haltedByBudget, false);
assert.deepEqual(res.steps.map((s) => s.agentName), ["sec", "cost", "summary"]);
assert.ok(res.steps.every((s) => typeof s.prefixHash === "string" && s.prefixHash.length >= 16));
assert.ok(res.totalEstimatedCostUsd > 0);
console.log("TS_FLOW_E2E_OK");
"""
            proc = subprocess.run(
                [node_bin, "--input-type=module", "-e", script],
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            )
            assert "TS_FLOW_E2E_OK" in proc.stdout
    finally:
        upstream.shutdown()
        upstream.server_close()


def test_ctxir_desk_scaffold_security_and_flatpak_manifest() -> None:
    root = Path(__file__).resolve().parents[2]
    desk = root / "apps" / "ctxir-desk"
    tauri_cfg = json.loads((desk / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
    assert tauri_cfg["productName"] == "ctxir-desk"
    assert tauri_cfg["identifier"] == "io.github.arm00pv.CtxirDesk"
    assert "binaries/ctxir-proxy" in tauri_cfg["bundle"]["externalBin"]
    assert "default-src 'self'" in tauri_cfg["app"]["security"]["csp"]

    app_js = (desk / "ui" / "app.js").read_text(encoding="utf-8")
    assert "localStorage" not in app_js and "sessionStorage" not in app_js
    assert "/ui/inspect" in app_js and "/admin/tenants" in app_js

    flatpak_yml = (desk / "flatpak" / "io.github.arm00pv.CtxirDesk.yml").read_text(encoding="utf-8")
    assert "id: io.github.arm00pv.CtxirDesk" in flatpak_yml
    assert "io.github.arm00pv.CtxirDesk.metainfo.xml" in flatpak_yml
