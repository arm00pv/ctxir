"""Phase 33 (v1.12.0) tests: Per-model custom pricing overrides & sanitized JSONL audit logs."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import ctxir
from ctxir import CtxirProxyServer, ProxyConfig


def test_python_proxy_model_pricing_overrides_and_sanitized_audit_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ctxir.__version__ >= "1.12.0"

    class _StubUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            raw = b'{"choices":[{"message":{"content":"audit-ok"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _StubUpstream)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    up_url = f"http://{up_srv.server_address[0]}:{up_srv.server_address[1]}"

    policy_file = tmp_path / "mp_policy.json"
    audit_file = tmp_path / "logs" / "audit.jsonl"
    policy_file.write_text(
        json.dumps(
            {
                "model_pricing": {
                    "gpt-4o-mini": {
                        "input_per_million_usd": 0.15,
                        "cached_input_per_million_usd": 0.015,
                    },
                    "claude-opus-*": {
                        "input_per_million_usd": 15.0,
                        "cached_input_per_million_usd": 1.5,
                        "cache_write_per_million_usd": 18.75,
                    },
                },
                "default": {"allowed_models": ["gpt-4o-mini", "claude-opus-*"]},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CTXIR_PROXY_API_KEY", "audit-py-secret-33")
    monkeypatch.setenv("CTXIR_POLICY_FILE", str(policy_file))
    monkeypatch.setenv("CTXIR_AUDIT_LOG", str(audit_file))
    cfg = ProxyConfig.from_env(upstream_base_url=up_url, host="127.0.0.1", port=0)
    assert cfg.audit_log_path == str(audit_file)

    prompt = "Super secret customer PII text that must NEVER appear in audit logs. " * 10

    try:
        with CtxirProxyServer(cfg) as proxy:
            with urllib.request.urlopen(f"{proxy.base_url}/health", timeout=5) as hr:
                health = json.loads(hr.read().decode("utf-8"))
            assert health["audit_log_enabled"] is True

            def _send(model: str, tag: str) -> tuple[int, dict[str, str]]:
                req = urllib.request.Request(
                    f"{proxy.base_url}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": model,
                            "messages": [{"role": "user", "content": f"{tag} {prompt}"}],
                        }
                    ).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Ctxir-Api-Key": "audit-py-secret-33",
                        "X-Ctxir-Tenant": "finops",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}

            st_mini, h_mini = _send("gpt-4o-mini", "call-mini")
            st_opus, h_opus = _send("claude-opus-4-5", "call-opus")
            assert st_mini == 200 and st_opus == 200
            mini_cost = float(h_mini["x-ctxir-est-cost-usd"])
            opus_cost = float(h_opus["x-ctxir-est-cost-usd"])
            assert mini_cost > 0.0
            assert opus_cost > mini_cost * 50.0

            with pytest.raises(urllib.error.HTTPError) as exc_deny:
                _send("forbidden-model", "call-deny")
            assert exc_deny.value.code == 403

            pol_req = urllib.request.Request(
                f"{proxy.base_url}/admin/policy",
                headers={"X-Ctxir-Api-Key": "audit-py-secret-33"},
                method="GET",
            )
            with urllib.request.urlopen(pol_req, timeout=5) as pr:
                pol = json.loads(pr.read().decode("utf-8"))
            assert "claude-opus-*" in pol["model_pricing"]
            assert pol["model_pricing"]["gpt-4o-mini"]["input_per_million_usd"] == pytest.approx(0.15)

            with urllib.request.urlopen(f"{proxy.base_url}/metrics/prometheus", timeout=5) as pmr:
                prom = pmr.read().decode("utf-8")
            assert "ctxir_proxy_audit_events_written_total 3" in prom

        audit_raw = audit_file.read_text(encoding="utf-8")
        assert "Super secret customer PII" not in audit_raw
        assert "audit-py-secret-33" not in audit_raw
        entries = [json.loads(line) for line in audit_raw.splitlines() if line.strip()]
        assert [e["event"] for e in entries] == ["allowed", "allowed", "policy_denied"]
        assert entries[1]["model"] == "claude-opus-4-5"
        assert entries[1]["estimated_cost_usd"] > mini_cost * 50.0
    finally:
        up_srv.shutdown()
        up_srv.server_close()


def test_helm_chart_wires_audit_log() -> None:
    root = Path(__file__).resolve().parents[2]
    values = (root / "charts" / "ctxir-proxy" / "values.yaml").read_text(encoding="utf-8")
    deploy = (
        root / "charts" / "ctxir-proxy" / "templates" / "deployment.yaml"
    ).read_text(encoding="utf-8")
    assert "auditLog:" in values
    assert "CTXIR_AUDIT_LOG" in deploy
