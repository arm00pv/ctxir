"""Phase 21 (v1.0.0) tests: Active background replica health probing, recovery, & 1.0.0 stability."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import ctxir
from ctxir import CtxirProxyServer, ProxyConfig, rank_replicas_hrw


def _start_toggleable_replica(label: str, healthy_flag: list[bool]) -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            code = 200 if healthy_flag[0] else 503
            raw = json.dumps({"ok": healthy_flag[0], "replica": label}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(n)
            raw = json.dumps({"ok": True, "replica": label}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    h, p = srv.server_address
    return srv, f"http://{h}:{p}"


def _wait_until(predicate: Any, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.03)
    return False


def test_active_health_probing_demotes_unhealthy_and_recovers() -> None:
    assert ctxir.parse_version_tuple(ctxir.__version__) >= (1, 0, 0)

    r1_ok = [False]  # Starts returning HTTP 503 on /health!
    r2_ok = [True]
    s1, url1 = _start_toggleable_replica("gpu-1", r1_ok)
    s2, url2 = _start_toggleable_replica("gpu-2", r2_ok)
    try:
        # Pick a system prompt whose HRW #1 replica is url1
        chosen_prompt = None
        for i in range(50):
            prompt = f"Active health test prompt {i}"
            key = (
                ctxir.ContextFrame()
                .with_pinned_prefix("sys-0", prompt)
                .fork_through("memory_slice")
                .root_prefix_hash()
            )
            assert key is not None
            if rank_replicas_hrw(key, [url1, url2])[0] == url1:
                chosen_prompt = prompt
                break
        assert chosen_prompt is not None

        cfg = ProxyConfig(
            upstream_base_url=url1,
            upstream_base_urls=[url1, url2],
            host="127.0.0.1",
            port=0,
            health_check_interval_s=0.05,
            health_check_path="/health",
        )
        with CtxirProxyServer(cfg) as proxy:
            # Wait for background prober to detect url1=False, url2=True
            assert _wait_until(
                lambda: proxy.metrics.replica_health_snapshot().get(url1) is False
                and proxy.metrics.replica_health_snapshot().get(url2) is True
            )

            # Prometheus & /health reflect active health status
            with urllib.request.urlopen(f"{proxy.base_url}/metrics/prometheus", timeout=5) as pr:
                prom = pr.read().decode("utf-8")
            assert f'ctxir_proxy_replica_healthy{{replica="{url1}"}} 0' in prom
            assert f'ctxir_proxy_replica_healthy{{replica="{url2}"}} 1' in prom

            # Request proactively bypasses url1 and lands on url2 with ZERO failover hops!
            req = urllib.request.Request(
                f"{proxy.base_url}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "gpt-4o",
                        "messages": [
                            {"role": "system", "content": chosen_prompt},
                            {"role": "user", "content": "Hi"},
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.headers.get("X-Ctxir-Target-Replica") == url2
                body = json.loads(resp.read().decode("utf-8"))
                assert body["replica"] == "gpu-2"
            assert proxy.metrics.failover_events == 0

            # Now recover gpu-1 -> prober flips url1 back to True and HRW re-pins to gpu-1!
            r1_ok[0] = True
            assert _wait_until(
                lambda: proxy.metrics.replica_health_snapshot().get(url1) is True
            )
            with urllib.request.urlopen(req, timeout=5) as resp2:
                assert resp2.headers.get("X-Ctxir-Target-Replica") == url1
                body2 = json.loads(resp2.read().decode("utf-8"))
                assert body2["replica"] == "gpu-1"
    finally:
        s1.shutdown()
        s1.server_close()
        s2.shutdown()
        s2.server_close()


def test_env_health_flags_and_v1_production_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CTXIR_HEALTH_INTERVAL_S", "2.5")
    monkeypatch.setenv("CTXIR_HEALTH_PATH", "/v1/models")
    cfg = ProxyConfig.from_env()
    assert cfg.health_check_interval_s == 2.5
    assert cfg.health_check_path == "/v1/models"

    root = Path(__file__).resolve().parents[2]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{ctxir.__version__}"' in pyproject
    assert "Development Status :: 5 - Production/Stable" in pyproject
