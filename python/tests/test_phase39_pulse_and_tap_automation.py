"""Phase 39 tests: ctxir-pulse closed-loop FinOps collector & control plane + tap publish automation."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from ctxir import (
    CtxirProxyServer,
    CtxirPulseServer,
    ProxyConfig,
    PulseConfig,
)


def test_pulse_closed_loop_with_live_proxy_otlp_hmac_webhooks_audit_and_policy_push(
    tmp_path: Path,
) -> None:
    db_path = str(tmp_path / "pulse.sqlite3")
    policy_path = tmp_path / "edge_policy.json"
    audit_path = tmp_path / "edge_audit.jsonl"

    policy_path.write_text(
        json.dumps(
            {
                "default": {"allowed_models": ["gpt-4o"]},
                "tenants": {"team-alpha": {"allowed_models": ["gpt-4o"]}},
            }
        ),
        encoding="utf-8",
    )

    class _StubUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "id": "chatcmpl-pulse-e2e",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 8, "total_tokens": 1208},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _StubUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()

    try:
        pulse_cfg = PulseConfig(
            host="127.0.0.1",
            port=0,
            db_path=db_path,
            webhook_secret="pulse-hmac-secret",
            admin_api_key="pulse-admin-key",
        )
        with CtxirPulseServer(pulse_cfg) as pulse:
            proxy_cfg = ProxyConfig(
                upstream_base_url=f"http://127.0.0.1:{upstream.server_address[1]}",
                host="127.0.0.1",
                port=0,
                proxy_api_key="edge-admin-key",
                policy_file=str(policy_path),
                audit_log_path=str(audit_path),
                pricing_profile="anthropic",
                otlp_endpoint=f"{pulse.base_url}/ingest/otlp",
                otlp_service_name="edge-us-east-1",
                webhook_url=f"{pulse.base_url}/ingest/webhook",
                webhook_secret="pulse-hmac-secret",
            )
            with CtxirProxyServer(proxy_cfg) as proxy:
                # 1. Send 2 allowed requests to warm cache + emit OTLP spans + write audit log
                long_sys = "Enterprise financial policy rules. " * 140
                for turn in range(2):
                    req = urllib.request.Request(
                        f"{proxy.base_url}/v1/chat/completions",
                        data=json.dumps(
                            {
                                "model": "gpt-4o",
                                "messages": [
                                    {"role": "system", "content": f"{long_sys}\nrequest_id: r-{turn}"},
                                    {"role": "user", "content": f"Turn {turn}"},
                                ],
                            }
                        ).encode("utf-8"),
                        headers={
                            "Content-Type": "application/json",
                            "X-Ctxir-Api-Key": "edge-admin-key",
                            "X-Ctxir-Tenant": "team-alpha",
                        },
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        assert resp.status == 200

                # 2. Trigger a policy_denied (403) -> edge proxy fires real HMAC-SHA256 webhook to pulse!
                denied_req = urllib.request.Request(
                    f"{proxy.base_url}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": "claude-opus-4-5",
                            "messages": [{"role": "user", "content": "Disallowed model"}],
                        }
                    ).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Ctxir-Api-Key": "edge-admin-key",
                        "X-Ctxir-Tenant": "team-alpha",
                    },
                    method="POST",
                )
                with pytest.raises(urllib.error.HTTPError) as exc:
                    urllib.request.urlopen(denied_req, timeout=5)
                assert exc.value.code == 403

                # 3. Verify tampered webhook signature is rejected with 401
                bad_hook = urllib.request.Request(
                    f"{pulse.base_url}/ingest/webhook",
                    data=b'{"event":"policy_denied","tenant":"evil"}',
                    headers={
                        "Content-Type": "application/json",
                        "X-Ctxir-Signature-256": "sha256=" + "0" * 64,
                    },
                    method="POST",
                )
                with pytest.raises(urllib.error.HTTPError) as hook_exc:
                    urllib.request.urlopen(bad_hook, timeout=5)
                assert hook_exc.value.code == 401

                # 4. Ingest sanitized edge audit JSONL into pulse (batch)
                audit_bytes = audit_path.read_bytes()
                ingest_req = urllib.request.Request(
                    f"{pulse.base_url}/ingest/audit",
                    data=audit_bytes,
                    headers={
                        "Content-Type": "application/x-ndjson",
                        "X-Ctxir-Api-Key": "pulse-admin-key",
                        "X-Ctxir-Cluster": "edge-us-east-1",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(ingest_req, timeout=5) as resp:
                    ing = json.loads(resp.read().decode("utf-8"))
                    assert ing["accepted"] is True and ing["ingested"] >= 3

                # Wait briefly for async background OTLP + webhook threads from proxy
                alerts_data: dict[str, Any] = {}
                for _ in range(30):
                    req_a = urllib.request.Request(
                        f"{pulse.base_url}/api/alerts?tenant=team-alpha",
                        headers={"X-Ctxir-Api-Key": "pulse-admin-key"},
                    )
                    with urllib.request.urlopen(req_a, timeout=5) as resp:
                        alerts_data = json.loads(resp.read().decode("utf-8"))
                    if alerts_data["count"] >= 1:
                        break
                    time.sleep(0.1)

                assert alerts_data["count"] >= 1
                assert alerts_data["alerts"][0]["event_type"] == "policy_denied"
                assert alerts_data["alerts"][0]["signature_verified"] is True

                # 5. Centralized Policy Push from ctxir-pulse -> live reload on edge ctxir-proxy!
                push_req = urllib.request.Request(
                    f"{pulse.base_url}/api/policies/push",
                    data=json.dumps(
                        {
                            "policy": {
                                "default": {"allowed_models": ["gpt-4o", "claude-opus-4-5"]},
                                "tenants": {"team-alpha": {"allowed_models": ["gpt-4o", "claude-opus-4-5"]}},
                            },
                            "targets": [
                                {
                                    "url": proxy.base_url,
                                    "api_key": "edge-admin-key",
                                    "policy_file": str(policy_path),
                                }
                            ],
                        }
                    ).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Ctxir-Api-Key": "pulse-admin-key",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(push_req, timeout=5) as resp:
                    pushed = json.loads(resp.read().decode("utf-8"))
                    assert pushed["pushed"] is True
                    assert pushed["results"][0]["ok"] is True

                # Now claude-opus-4-5 succeeds on the live edge proxy without restart!
                now_ok = urllib.request.Request(
                    f"{proxy.base_url}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": "claude-opus-4-5",
                            "messages": [{"role": "user", "content": "Allowed after pulse push!"}],
                        }
                    ).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Ctxir-Api-Key": "edge-admin-key",
                        "X-Ctxir-Tenant": "team-alpha",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(now_ok, timeout=5) as resp:
                    assert resp.status == 200

                # 6. Check /api/summary and /ui security headers
                sum_req = urllib.request.Request(
                    f"{pulse.base_url}/api/summary",
                    headers={"X-Ctxir-Api-Key": "pulse-admin-key"},
                )
                with urllib.request.urlopen(sum_req, timeout=5) as resp:
                    summary = json.loads(resp.read().decode("utf-8"))
                assert summary["total_events"] >= 3
                assert summary["total_est_cost_usd"] > 0.0
                assert summary["policy_revisions_pushed"] == 1
                assert summary["alerts_by_type"].get("policy_denied", 0) >= 1

                with urllib.request.urlopen(f"{pulse.base_url}/ui", timeout=5) as resp:
                    html = resp.read().decode("utf-8")
                    assert resp.headers.get("X-Frame-Options") == "DENY"
                    assert "ctxir-pulse" in html and "localStorage" not in html

        # 7. Verify SQLite persistence across restart
        with CtxirPulseServer(pulse_cfg) as pulse2:
            req_s = urllib.request.Request(
                f"{pulse2.base_url}/api/summary",
                headers={"X-Ctxir-Api-Key": "pulse-admin-key"},
            )
            with urllib.request.urlopen(req_s, timeout=5) as resp:
                persisted = json.loads(resp.read().decode("utf-8"))
            assert persisted["total_events"] >= 3
            assert persisted["policy_revisions_pushed"] == 1
    finally:
        upstream.shutdown()
        upstream.server_close()


def test_release_workflow_includes_automated_tap_publish_job() -> None:
    import ctxir

    assert ctxir.__version__ == "1.14.0"
    root = Path(__file__).resolve().parents[2]
    wf = (root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "publish_taps:" in wf
    assert "ENABLE_TAP_PUBLISH" in wf
    assert "TAP_GITHUB_TOKEN" in wf
    assert "scripts/generate_manifests.py" in wf
    assert "arm00pv/homebrew-tap" in wf
    assert "arm00pv/scoop-bucket" in wf
