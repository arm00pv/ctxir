"""Phase 29 (v1.8.0) tests: Live policy hot-reload & persistent daily tenant quota snapshots."""

from __future__ import annotations

import json
import shutil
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
from ctxir import CtxirProxyServer, ProxyConfig, hmac_sha256_hex


def test_python_proxy_hot_reloads_policy_and_persists_quota_state_across_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ctxir.parse_version_tuple(ctxir.__version__) >= (1, 8, 0)

    class _StubUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            raw = b'{"choices":[{"message":{"content":"hot-reload-ok"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    captured_webhooks: list[tuple[str, str, bytes]] = []
    wh_lock = threading.Lock()

    class _StubWebhook(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(n)
            with wh_lock:
                captured_webhooks.append(
                    (
                        self.headers.get("X-Ctxir-Event") or "",
                        self.headers.get("X-Ctxir-Signature-256") or "",
                        raw,
                    )
                )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b"{}")

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubUpstream)
    wh_srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubWebhook)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    threading.Thread(target=wh_srv.serve_forever, daemon=True).start()
    up_url = f"http://{up_srv.server_address[0]}:{up_srv.server_address[1]}"
    wh_url = f"http://{wh_srv.server_address[0]}:{wh_srv.server_address[1]}/hooks"

    policy_file = tmp_path / "policy.json"
    state_file = tmp_path / "state" / "quota-state.json"
    policy_file.write_text(
        json.dumps(
            {
                "default": {"daily_tokens": 500, "allowed_models": ["gpt-4o-mini"]},
                "tenants": {
                    "acme": {"daily_tokens": 500, "allowed_models": ["gpt-4o-mini"]},
                },
            }
        ),
        encoding="utf-8",
    )

    wh_secret = "whsec_hot_reload_key_77"
    monkeypatch.setenv("CTXIR_PROXY_API_KEY", "admin-secret-29")
    monkeypatch.setenv("CTXIR_POLICY_FILE", str(policy_file))
    monkeypatch.setenv("CTXIR_POLICY_WATCH_INTERVAL_S", "0.05")
    monkeypatch.setenv("CTXIR_STATE_FILE", str(state_file))
    monkeypatch.setenv("CTXIR_WEBHOOK_URL", wh_url)
    monkeypatch.setenv("CTXIR_WEBHOOK_SECRET", wh_secret)

    cfg = ProxyConfig.from_env(upstream_base_url=up_url, host="127.0.0.1", port=0)
    assert cfg.policy_watch_interval_s == pytest.approx(0.05)
    assert cfg.state_file == str(state_file)

    try:
        with CtxirProxyServer(cfg) as proxy:
            with urllib.request.urlopen(f"{proxy.base_url}/health", timeout=5) as hr:
                health = json.loads(hr.read().decode("utf-8"))
            assert health["policy_watch_enabled"] is True
            assert health["state_file_enabled"] is True

            # 1. Unauthenticated POST /admin/policy/reload -> 401
            unauth_req = urllib.request.Request(
                f"{proxy.base_url}/admin/policy/reload", data=b"", method="POST"
            )
            with pytest.raises(urllib.error.HTTPError) as exc_401:
                urllib.request.urlopen(unauth_req, timeout=5)
            assert exc_401.value.code == 401

            # 2. Initial policy blocks gpt-4o (403) and allows gpt-4o-mini (200) -> writes state_file
            def _call(model: str) -> tuple[int, dict[str, str]]:
                req = urllib.request.Request(
                    f"{proxy.base_url}/v1/chat/completions",
                    data=json.dumps(
                        {"model": model, "messages": [{"role": "user", "content": "hello world"}]}
                    ).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Ctxir-Api-Key": "admin-secret-29",
                        "X-Ctxir-Tenant": "acme",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    return int(r.status), dict(r.headers.items())

            with pytest.raises(urllib.error.HTTPError) as exc_403:
                _call("gpt-4o")
            assert exc_403.value.code == 403

            st_mini, hdr_mini = _call("gpt-4o-mini")
            assert st_mini == 200
            assert hdr_mini.get("X-Ctxir-Tenant-Tokens-Limit") == "500"
            assert state_file.is_file()

            # 3. Upgrade acme plan on disk & call POST /admin/policy/reload (also test via @ctxir/sdk on Node!)
            policy_file.write_text(
                json.dumps(
                    {
                        "default": {"daily_tokens": 500, "allowed_models": ["gpt-4o-mini"]},
                        "tenants": {
                            "acme": {
                                "daily_tokens": 1200,
                                "allowed_models": ["gpt-4o", "gpt-4o-mini"],
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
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
  proxyApiKey: "admin-secret-29",
}});
const res = await client.reloadPolicy();
assert.equal(res.reloaded, true);
assert.equal(res.tenants_count, 1);
assert.ok((res.reload_count ?? 0) >= 1);
console.log("TS_RELOAD_OK");
"""
                proc = subprocess.run(
                    [node_bin, "--input-type=module", "-e", script],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=True,
                )
                assert "TS_RELOAD_OK" in proc.stdout
            else:
                reload_req = urllib.request.Request(
                    f"{proxy.base_url}/admin/policy/reload",
                    data=b"",
                    headers={"X-Ctxir-Api-Key": "admin-secret-29"},
                    method="POST",
                )
                with urllib.request.urlopen(reload_req, timeout=5) as rr:
                    rdata = json.loads(rr.read().decode("utf-8"))
                assert rdata["reloaded"] is True

            st_4o, hdr_4o = _call("gpt-4o")
            assert st_4o == 200
            assert hdr_4o.get("X-Ctxir-Tenant-Tokens-Limit") == "1200"

            # 4. Malformed policy edit -> POST /admin/policy/reload returns 422 AND preserves active policy
            policy_file.write_text("{invalid json", encoding="utf-8")
            bad_reload_req = urllib.request.Request(
                f"{proxy.base_url}/admin/policy/reload",
                data=b"",
                headers={"X-Ctxir-Api-Key": "admin-secret-29"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_422:
                urllib.request.urlopen(bad_reload_req, timeout=5)
            assert exc_422.value.code == 422
            st_still_ok, _ = _call("gpt-4o")
            assert st_still_ok == 200

            # 5. Valid edit picked up automatically by background file watcher (2500 token cap)
            policy_file.write_text(
                json.dumps(
                    {
                        "tenants": {
                            "acme": {
                                "daily_tokens": 2500,
                                "allowed_models": ["gpt-4o", "gpt-4o-mini"],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            deadline = time.monotonic() + 2.0
            watched_ok = False
            while time.monotonic() < deadline:
                _, h = _call("gpt-4o")
                if h.get("X-Ctxir-Tenant-Tokens-Limit") == "2500":
                    watched_ok = True
                    break
                time.sleep(0.04)
            assert watched_ok, "policy watcher did not auto-reload updated policy"

            # Verify signed policy_reloaded webhook & Prometheus counters
            w_deadline = time.monotonic() + 2.0
            while time.monotonic() < w_deadline:
                with wh_lock:
                    if any(ev == "policy_reloaded" for ev, _, _ in captured_webhooks):
                        break
                time.sleep(0.02)
            with wh_lock:
                reloaded_events = [
                    (ev, sig, raw) for ev, sig, raw in captured_webhooks if ev == "policy_reloaded"
                ]
            assert reloaded_events, "expected policy_reloaded webhook event"
            for ev, sig, raw in reloaded_events:
                assert sig == f"sha256={hmac_sha256_hex(wh_secret, raw)}"

            with urllib.request.urlopen(f"{proxy.base_url}/metrics", timeout=5) as mr:
                snap_before = json.loads(mr.read().decode("utf-8"))
            used_before = snap_before["tenant_tokens_today"]["acme"]
            assert used_before > 0
            assert snap_before["policy_reloads"] >= 2
            assert snap_before["policy_reload_errors"] >= 1

            with urllib.request.urlopen(f"{proxy.base_url}/metrics/prometheus", timeout=5) as pr:
                prom = pr.read().decode("utf-8")
            assert "ctxir_proxy_policy_reloads_total " in prom
            assert "ctxir_proxy_policy_reload_errors_total " in prom

        # 6. Restart a brand-new server with the same state_file -> acme usage restored immediately!
        with CtxirProxyServer(cfg) as proxy2:
            with urllib.request.urlopen(f"{proxy2.base_url}/metrics", timeout=5) as mr2:
                snap_after = json.loads(mr2.read().decode("utf-8"))
            assert snap_after["tenant_tokens_today"]["acme"] == used_before
    finally:
        up_srv.shutdown()
        up_srv.server_close()
        wh_srv.shutdown()
        wh_srv.server_close()


def test_helm_chart_wires_policy_watch_and_state_persistence() -> None:
    root = Path(__file__).resolve().parents[2]
    values = (root / "charts" / "ctxir-proxy" / "values.yaml").read_text(encoding="utf-8")
    deploy = (
        root / "charts" / "ctxir-proxy" / "templates" / "deployment.yaml"
    ).read_text(encoding="utf-8")
    assert "policyWatchIntervalSeconds:" in values
    assert "statePersistence:" in values
    assert "CTXIR_POLICY_WATCH_INTERVAL_S" in deploy
    assert "CTXIR_STATE_FILE" in deploy
    assert "/var/lib/ctxir" in deploy
