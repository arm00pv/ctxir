"""Phase 26 (v1.5.0) tests: Constant-time inbound proxy auth & per-tenant daily token quotas."""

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


def test_python_proxy_inbound_auth_dual_headers_and_daily_tenant_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ctxir.parse_version_tuple(ctxir.__version__) >= (1, 5, 0)

    upstream_headers_seen: list[dict[str, str]] = []

    class _UpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            upstream_headers_seen.append({k.lower(): v for k, v in self.headers.items()})
            raw = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _UpstreamHandler)
    threading.Thread(target=up_srv.serve_forever, daemon=True).start()
    up_url = f"http://{up_srv.server_address[0]}:{up_srv.server_address[1]}"

    try:
        monkeypatch.setenv("CTXIR_PROXY_API_KEY", "proxy-master-secret-77")
        monkeypatch.setenv("CTXIR_TENANT_DAILY_TOKENS", "50")
        cfg = ProxyConfig.from_env(upstream_base_url=up_url, host="127.0.0.1", port=0)
        assert cfg.proxy_api_key == "proxy-master-secret-77"
        assert cfg.tenant_daily_tokens == 50

        with CtxirProxyServer(cfg) as proxy:
            # /health remains open for Kubernetes probes and NEVER leaks the proxy API key
            with urllib.request.urlopen(f"{proxy.base_url}/health", timeout=5) as hr:
                health_raw = hr.read().decode("utf-8")
            assert "proxy-master-secret-77" not in health_raw
            health = json.loads(health_raw)
            assert health["proxy_auth_enabled"] is True
            assert health["tenant_daily_tokens"] == 50

            small = json.dumps(
                {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello world"}]}
            ).encode("utf-8")
            big = json.dumps(
                {
                    "model": "gpt-4o",
                    "messages": [
                        {
                            "role": "user",
                            "content": "This prompt clearly exceeds fifteen calibrated tokens so the tenant daily cap must reject it before hitting upstream.",
                        }
                    ],
                }
            ).encode("utf-8")

            def _call(
                path: str, data: bytes, hdrs: dict[str, str]
            ) -> tuple[int, dict[str, str], dict[str, Any]]:
                req = urllib.request.Request(
                    f"{proxy.base_url}{path}",
                    data=data,
                    headers={"Content-Type": "application/json", **hdrs},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as r:
                        return (
                            int(r.status),
                            {k.lower(): v for k, v in r.headers.items()},
                            json.loads(r.read().decode("utf-8")),
                        )
                except urllib.error.HTTPError as exc:
                    return (
                        int(exc.code),
                        {k.lower(): v for k, v in exc.headers.items()},
                        json.loads(exc.read().decode("utf-8")),
                    )

            # 1. Unauthenticated /v1/chat/completions & /ui/inspect -> HTTP 401
            s_unauth, h_unauth, _ = _call("/v1/chat/completions", small, {})
            assert s_unauth == 401
            assert "bearer" in h_unauth.get("www-authenticate", "").lower()

            s_inspect, _, _ = _call(
                "/ui/inspect",
                json.dumps({"path": "/v1/chat/completions", "body": json.loads(small)}).encode(),
                {"X-Ctxir-Api-Key": "wrong-key"},
            )
            assert s_inspect == 401

            # 2. Dual-header auth: X-Ctxir-Api-Key stripped before upstream, upstream Authorization preserved!
            s_ok, h_ok, _ = _call(
                "/v1/chat/completions",
                small,
                {
                    "X-Ctxir-Api-Key": "proxy-master-secret-77",
                    "Authorization": "Bearer sk-upstream-provider-key",
                    "X-Ctxir-Tenant": "acme",
                },
            )
            assert s_ok == 200
            assert h_ok["x-ctxir-tenant-tokens-limit"] == "50"
            assert int(h_ok["x-ctxir-tenant-tokens-used"]) > 0
            assert "x-ctxir-api-key" not in upstream_headers_seen[0]
            assert upstream_headers_seen[0].get("authorization") == "Bearer sk-upstream-provider-key"

            # 3. Exceeding tenant `acme` daily token quota -> HTTP 429 before hitting upstream!
            calls_before = len(upstream_headers_seen)
            s_quota, h_quota, b_quota = _call(
                "/v1/chat/completions",
                big,
                {
                    "X-Ctxir-Api-Key": "proxy-master-secret-77",
                    "X-Ctxir-Tenant": "acme",
                },
            )
            assert s_quota == 429
            assert "quota exceeded" in b_quota["error"]
            assert int(h_quota["retry-after"]) >= 1
            assert len(upstream_headers_seen) == calls_before  # Never reached upstream!

            # 4. Separate tenant `globex` authenticating via Bearer fallback succeeds independently!
            s_globex, _, _ = _call(
                "/v1/chat/completions",
                small,
                {
                    "Authorization": "Bearer proxy-master-secret-77",
                    "X-Ctxir-Tenant": "globex",
                },
            )
            assert s_globex == 200

            # 5. /metrics & /metrics/prometheus expose tenant usage & counters without leaking secrets
            with urllib.request.urlopen(f"{proxy.base_url}/metrics", timeout=5) as mr:
                metrics_json = json.loads(mr.read().decode("utf-8"))
            assert metrics_json["unauthorized_requests"] == 2
            assert metrics_json["quota_exceeded_requests"] == 1
            assert "acme" in metrics_json["tenant_tokens_today"]
            assert "globex" in metrics_json["tenant_tokens_today"]

            with urllib.request.urlopen(f"{proxy.base_url}/metrics/prometheus", timeout=5) as pr:
                prom = pr.read().decode("utf-8")
            assert "ctxir_proxy_unauthorized_requests_total 2" in prom
            assert "ctxir_proxy_quota_exceeded_requests_total 1" in prom
            assert 'ctxir_proxy_tenant_tokens_today{tenant="acme"}' in prom
            assert 'ctxir_proxy_tenant_tokens_today{tenant="globex"}' in prom
            assert "proxy-master-secret-77" not in prom
    finally:
        up_srv.shutdown()
        up_srv.server_close()


def test_helm_chart_wires_secret_proxy_auth_and_daily_token_quota() -> None:
    root = Path(__file__).resolve().parents[2]
    deploy_tpl = (
        root / "charts" / "ctxir-proxy" / "templates" / "deployment.yaml"
    ).read_text(encoding="utf-8")
    values = (root / "charts" / "ctxir-proxy" / "values.yaml").read_text(encoding="utf-8")
    assert "CTXIR_PROXY_API_KEY" in deploy_tpl
    assert "CTXIR_TENANT_DAILY_TOKENS" in deploy_tpl
    assert "proxyApiKeySecret:" in values
    assert "tenantDailyTokens:" in values
