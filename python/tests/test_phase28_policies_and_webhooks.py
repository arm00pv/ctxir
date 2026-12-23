"""Phase 28 (v1.7.0) tests: Per-tenant policy tiers & HMAC-SHA256 signed event webhooks."""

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
from ctxir import CtxirProxyServer, PolicyConfig, ProxyConfig, hmac_sha256_hex


def test_hmac_sha256_matches_rfc4231_and_policy_config_validation(tmp_path: Path) -> None:
    assert ctxir.parse_version_tuple(ctxir.__version__) >= (1, 7, 0)
    assert (
        hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?")
        == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    )

    bad_path = tmp_path / "bad_policy.json"
    bad_path.write_text('{"default": {"rpm": "not-an-int"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="rpm"):
        PolicyConfig.from_json_file(str(bad_path))


def test_python_proxy_enforces_policy_tiers_model_allowlist_and_signed_webhooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Stub upstream LLM server
    class _StubUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            raw = b'{"choices":[{"message":{"content":"policy-ok"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    # 2. Stub webhook receiver capturing (event_hdr, sig_hdr, raw_body)
    captured_webhooks: list[tuple[str, str, bytes]] = []
    wh_lock = threading.Lock()

    class _StubWebhook(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(n)
            ev = self.headers.get("X-Ctxir-Event") or ""
            sig = self.headers.get("X-Ctxir-Signature-256") or ""
            with wh_lock:
                captured_webhooks.append((ev, sig, raw))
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
    wh_url = f"http://{wh_srv.server_address[0]}:{wh_srv.server_address[1]}/hooks/ctxir"

    policy_file = tmp_path / "policy.json"
    policy_file.write_text(
        json.dumps(
            {
                "default": {
                    "rpm": 120,
                    "burst": 10,
                    "daily_tokens": 50,
                    "allowed_models": ["gpt-4o-mini", "claude-3-*"],
                },
                "tenants": {
                    "enterprise": {
                        "rpm": 1000,
                        "daily_tokens": 50000,
                        "allowed_models": [],
                    },
                    "tight-rpm": {
                        "rpm": 1,
                        "burst": 1,
                        "daily_tokens": 5000,
                        "allowed_models": ["gpt-4o-mini"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    wh_secret = "whsec_python_test_secret_999"
    monkeypatch.setenv("CTXIR_POLICY_FILE", str(policy_file))
    monkeypatch.setenv("CTXIR_WEBHOOK_URL", wh_url)
    monkeypatch.setenv("CTXIR_WEBHOOK_SECRET", wh_secret)

    cfg = ProxyConfig.from_env(upstream_base_url=up_url, host="127.0.0.1", port=0)
    assert cfg.policy_file == str(policy_file)
    assert cfg.webhook_url == wh_url
    assert cfg.webhook_secret == wh_secret

    try:
        with CtxirProxyServer(cfg) as proxy:
            # /health exposes policy_loaded & webhook_enabled without leaking webhook_secret
            with urllib.request.urlopen(f"{proxy.base_url}/health", timeout=5) as hr:
                health_raw = hr.read().decode("utf-8")
                health = json.loads(health_raw)
            assert health["policy_loaded"] is True
            assert health["webhook_enabled"] is True
            assert wh_secret not in health_raw

            # 1. Free tenant requesting disallowed model `gpt-4o` -> HTTP 403 Forbidden
            req_403 = urllib.request.Request(
                f"{proxy.base_url}/v1/chat/completions",
                data=json.dumps(
                    {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Ctxir-Tenant": "free-user",
                },
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_403:
                urllib.request.urlopen(req_403, timeout=5)
            assert exc_403.value.code == 403
            err_403_body = json.loads(exc_403.value.read().decode("utf-8"))
            assert err_403_body["model"] == "gpt-4o"
            assert err_403_body["tenant"] == "free-user"

            # 2. Enterprise tenant requesting `gpt-4o` -> allowed (empty allowlist override) with 50k cap
            req_ent = urllib.request.Request(
                f"{proxy.base_url}/v1/chat/completions",
                data=json.dumps(
                    {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Ctxir-Tenant": "enterprise",
                },
                method="POST",
            )
            with urllib.request.urlopen(req_ent, timeout=5) as r_ent:
                assert int(r_ent.status) == 200
                assert r_ent.headers.get("X-Ctxir-Tenant-Tokens-Limit") == "50000"

            # 3. Free tenant requesting wildcard `claude-3-haiku` over 50-token daily cap -> 429 quota_exceeded
            long_prompt = (
                "This prompt is intentionally repeated and padded with plenty of words so that "
                "the calibrated token estimator reliably exceeds the fifty token default tier "
                "quota on the very first request, guaranteeing HTTP 429 quota_exceeded."
            )
            req_quota = urllib.request.Request(
                f"{proxy.base_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "claude-3-haiku",
                        "messages": [{"role": "user", "content": long_prompt}],
                    }
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Ctxir-Tenant": "free-user",
                },
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_quota:
                urllib.request.urlopen(req_quota, timeout=5)
            assert exc_quota.value.code == 429

            # 4. Tight-RPM tenant: 1st request succeeds, 2nd triggers 429 rate_limited
            small_payload = json.dumps(
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "ping"}]}
            ).encode("utf-8")
            for idx in range(2):
                req_rl = urllib.request.Request(
                    f"{proxy.base_url}/v1/chat/completions",
                    data=small_payload,
                    headers={
                        "Content-Type": "application/json",
                        "X-Ctxir-Tenant": "tight-rpm",
                    },
                    method="POST",
                )
                if idx == 0:
                    with urllib.request.urlopen(req_rl, timeout=5) as ok_r:
                        assert int(ok_r.status) == 200
                else:
                    with pytest.raises(urllib.error.HTTPError) as exc_rl:
                        urllib.request.urlopen(req_rl, timeout=5)
                    assert exc_rl.value.code == 429

            # Wait up to 3s for all 3 signed webhook deliveries
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                with wh_lock:
                    if len(captured_webhooks) >= 3:
                        break
                time.sleep(0.02)

            with wh_lock:
                events = list(captured_webhooks)
            assert len(events) >= 3, f"expected >=3 webhook events, got {len(events)}"
            ev_names = {ev for ev, _, _ in events}
            assert {"policy_denied", "quota_exceeded", "rate_limited"}.issubset(ev_names)

            for ev, sig, raw_body in events:
                expected = f"sha256={hmac_sha256_hex(wh_secret, raw_body)}"
                assert sig == expected, f"HMAC mismatch on {ev}"
                parsed = json.loads(raw_body.decode("utf-8"))
                assert parsed["event"] == ev
                assert parsed["version"] == ctxir.__version__

            # Verify Prometheus metrics and ensure secret never leaks
            with urllib.request.urlopen(f"{proxy.base_url}/metrics/prometheus", timeout=5) as pr:
                prom = pr.read().decode("utf-8")
            assert "ctxir_proxy_policy_denied_requests_total 1" in prom
            assert "ctxir_proxy_quota_exceeded_requests_total 1" in prom
            assert "ctxir_proxy_rate_limited_requests_total 1" in prom
            assert "ctxir_proxy_webhooks_delivered_total 3" in prom
            assert wh_secret not in prom

            # Cross-language verification: confirm @ctxir/sdk verifyWebhookSignature validates Python's signature!
            node_bin = shutil.which("node")
            if node_bin:
                ver_out = subprocess.check_output([node_bin, "--version"], text=True).strip().lstrip("v")
                if int(ver_out.split(".")[0]) >= 22:
                    root = Path(__file__).resolve().parents[2]
                    sdk_url = (root / "sdks" / "ts" / "src" / "index.ts").as_uri()
                    sample_ev, sample_sig, sample_raw = events[0]
                    script = f"""
import assert from "node:assert/strict";
import {{ verifyWebhookSignature }} from {json.dumps(sdk_url)};
const ok = await verifyWebhookSignature(
  {json.dumps(sample_raw.decode("utf-8"))},
  {json.dumps(sample_sig)},
  {json.dumps(wh_secret)},
);
assert.equal(ok, true, "cross-language signature verification failed for " + {json.dumps(sample_ev)});
console.log("CROSS_LANG_WEBHOOK_OK");
"""
                    proc = subprocess.run(
                        [node_bin, "--input-type=module", "-e", script],
                        capture_output=True,
                        text=True,
                        timeout=15,
                        check=True,
                    )
                    assert "CROSS_LANG_WEBHOOK_OK" in proc.stdout
    finally:
        up_srv.shutdown()
        up_srv.server_close()
        wh_srv.shutdown()
        wh_srv.server_close()


def test_helm_chart_wires_policy_configmap_and_webhook_secret() -> None:
    root = Path(__file__).resolve().parents[2]
    values = (root / "charts" / "ctxir-proxy" / "values.yaml").read_text(encoding="utf-8")
    deploy = (
        root / "charts" / "ctxir-proxy" / "templates" / "deployment.yaml"
    ).read_text(encoding="utf-8")
    assert "policyConfigMap:" in values
    assert "webhookUrl:" in values
    assert "webhookSecret:" in values
    assert "CTXIR_POLICY_FILE" in deploy
    assert "CTXIR_WEBHOOK_URL" in deploy
    assert "CTXIR_WEBHOOK_SECRET" in deploy
    assert "/etc/ctxir/policy" in deploy
