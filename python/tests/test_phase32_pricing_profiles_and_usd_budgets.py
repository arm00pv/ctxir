"""Phase 32 (v1.11.0) tests: Pricing profiles & hard per-tenant daily USD spend caps."""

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
from ctxir import CtxirProxyServer, ProxyConfig, resolve_pricing_profile


def test_pricing_profile_resolution_and_validation() -> None:
    assert ctxir.parse_version_tuple(ctxir.__version__) >= (1, 11, 0)
    name_v, pm_v = resolve_pricing_profile("vllm")
    name_o, pm_o = resolve_pricing_profile("openai")
    name_a, pm_a = resolve_pricing_profile("anthropic")
    assert (name_v, name_o, name_a) == ("vllm", "openai", "anthropic")
    assert pm_a.input_per_million_usd > pm_v.input_per_million_usd
    assert pm_o.input_per_million_usd > pm_v.input_per_million_usd
    with pytest.raises(ValueError, match="pricing_profile"):
        resolve_pricing_profile("unknown-cloud")


def test_python_proxy_enforces_pricing_profile_and_daily_usd_budget_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _StubUpstream(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            raw = b'{"choices":[{"message":{"content":"budget-ok"}}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    captured_events: list[str] = []
    ev_lock = threading.Lock()

    class _StubWebhook(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            with ev_lock:
                captured_events.append(self.headers.get("X-Ctxir-Event") or "")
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

    policy_file = tmp_path / "budget_policy.json"
    policy_file.write_text(
        json.dumps(
            {
                "default": {"daily_budget_usd": 0.0015},
                "tenants": {"whale": {"daily_budget_usd": 100.0}},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("CTXIR_PRICING_PROFILE", "anthropic")
    monkeypatch.setenv("CTXIR_POLICY_FILE", str(policy_file))
    monkeypatch.setenv("CTXIR_WEBHOOK_URL", wh_url)
    cfg = ProxyConfig.from_env(upstream_base_url=up_url, host="127.0.0.1", port=0)
    assert cfg.pricing_profile == "anthropic"

    big_text = "Enterprise financial analysis document paragraph with unique data. " * 18

    try:
        with CtxirProxyServer(cfg) as proxy:
            with urllib.request.urlopen(f"{proxy.base_url}/health", timeout=5) as hr:
                health = json.loads(hr.read().decode("utf-8"))
            assert health["pricing_profile"] == "anthropic"

            def _post(tenant: str, suffix: str) -> tuple[int, dict[str, str]]:
                req = urllib.request.Request(
                    f"{proxy.base_url}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": "claude-sonnet-4-5",
                            "messages": [{"role": "user", "content": f"{big_text} {suffix}"}],
                        }
                    ).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "X-Ctxir-Tenant": tenant,
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}

            # 1st starter request passes with X-Ctxir-Tenant-Budget-* headers
            st1, h1 = _post("starter", "call-1")
            assert st1 == 200
            assert h1["x-ctxir-tenant-budget-limit-usd"] == "0.001500"
            assert float(h1["x-ctxir-tenant-budget-used-usd"]) > 0.0

            # 2nd starter request exceeds $0.0015 cap -> HTTP 429 budget_exceeded!
            with pytest.raises(urllib.error.HTTPError) as exc:
                _post("starter", "call-2")
            assert exc.value.code == 429
            err_payload = json.loads(exc.value.read().decode("utf-8"))
            assert "budget" in err_payload["error"].lower()
            assert err_payload["budget_limit_usd"] == pytest.approx(0.0015)

            # Whale tenant succeeds with its $100 cap
            stw, hw = _post("whale", "call-w")
            assert stw == 200
            assert hw["x-ctxir-tenant-budget-limit-usd"] == "100.000000"

            # Wait for budget_exceeded webhook
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with ev_lock:
                    if "budget_exceeded" in captured_events:
                        break
                time.sleep(0.02)
            with ev_lock:
                assert "budget_exceeded" in captured_events

            # Verify /admin/tenants budget fields & Prometheus counter
            with urllib.request.urlopen(f"{proxy.base_url}/admin/tenants", timeout=5) as tr:
                ten = json.loads(tr.read().decode("utf-8"))
            by_id = {r["tenant"]: r for r in ten["tenants"]}
            assert by_id["starter"]["daily_budget_usd_limit"] == pytest.approx(0.0015)
            assert by_id["starter"]["budget_utilization_ratio"] > 0.5

            with urllib.request.urlopen(f"{proxy.base_url}/metrics/prometheus", timeout=5) as pr:
                prom = pr.read().decode("utf-8")
            assert "ctxir_proxy_budget_exceeded_requests_total 1" in prom

            # Cross-language Node 24 @ctxir/sdk verifies meta.tenantBudget & CtxirHttpError.isBudgetExceeded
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
import {{ CtxirClient, CtxirHttpError }} from {json.dumps(sdk_url)};
const whaleClient = new CtxirClient({{
  baseUrl: {json.dumps(proxy.base_url)},
  tenant: "whale",
}});
const okRes = await whaleClient.chatCompletions({{
  model: "claude-sonnet-4-5",
  messages: [{{ role: "user", content: "tiny ping" }}],
}});
assert.equal(okRes.meta.tenantBudget?.limitUsd, 100);

const starterClient = new CtxirClient({{
  baseUrl: {json.dumps(proxy.base_url)},
  tenant: "starter",
}});
await assert.rejects(
  () => starterClient.chatCompletions({{
    model: "claude-sonnet-4-5",
    messages: [{{ role: "user", content: {json.dumps(big_text + " ts-call")} }}],
  }}),
  (err) => err instanceof CtxirHttpError && err.status === 429 && err.isBudgetExceeded === true,
);
console.log("TS_BUDGET_OK");
"""
                proc = subprocess.run(
                    [node_bin, "--input-type=module", "-e", script],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=True,
                )
                assert "TS_BUDGET_OK" in proc.stdout
    finally:
        up_srv.shutdown()
        up_srv.server_close()
        wh_srv.shutdown()
        wh_srv.server_close()


def test_helm_chart_wires_pricing_profile_and_daily_usd_budget() -> None:
    root = Path(__file__).resolve().parents[2]
    values = (root / "charts" / "ctxir-proxy" / "values.yaml").read_text(encoding="utf-8")
    deploy = (
        root / "charts" / "ctxir-proxy" / "templates" / "deployment.yaml"
    ).read_text(encoding="utf-8")
    assert "pricingProfile:" in values
    assert "tenantDailyBudgetUsd:" in values
    assert "CTXIR_PRICING_PROFILE" in deploy
    assert "CTXIR_TENANT_DAILY_BUDGET_USD" in deploy
