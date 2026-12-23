"""Phase 20 tests: Multi-replica BLAKE3 Rendezvous (HRW) KV-cache affinity routing & failover."""

from __future__ import annotations

import json
import socket
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

import ctxir
from ctxir import CtxirProxyServer, ProxyConfig, rank_replicas_hrw


def _start_named_replica(label: str) -> tuple[ThreadingHTTPServer, list[dict[str, Any]], str]:
    hits: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            hits.append(
                {
                    "replica": label,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": body,
                }
            )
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
    return srv, hits, f"http://{h}:{p}"


def _post_chat(base_url: str, messages: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, Any]]:
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps({"model": "gpt-4o", "messages": messages}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return {k.lower(): v for k, v in resp.headers.items()}, json.loads(resp.read().decode("utf-8"))


def test_rank_replicas_hrw_determinism_and_minimal_churn() -> None:
    major, minor, _ = (int(x) for x in ctxir.__version__.split(".")[:3])
    assert (major, minor) >= (0, 9)

    replicas_4 = [f"http://gpu-{i}:8000" for i in range(4)]
    replicas_3 = replicas_4[:3]

    # Deterministic regardless of input order
    r1 = rank_replicas_hrw("prefix-alpha", replicas_4)
    r2 = rank_replicas_hrw("prefix-alpha", list(reversed(replicas_4)))
    assert r1 == r2
    assert len(r1) == 4

    # Removing 1 of 4 nodes preserves primary assignment for ~75% of keys (minimal churn)
    preserved = 0
    for i in range(200):
        key = f"tenant-prefix-{i}"
        p4 = rank_replicas_hrw(key, replicas_4)[0]
        p3 = rank_replicas_hrw(key, replicas_3)[0]
        if p4 == p3:
            preserved += 1
    assert preserved >= 120, f"HRW should preserve ~75% of primary keys, got {preserved}/200"


def test_proxy_multi_replica_affinity_routing_and_automatic_failover() -> None:
    s1, hits1, url1 = _start_named_replica("gpu-1")
    s2, hits2, url2 = _start_named_replica("gpu-2")
    s3, hits3, url3 = _start_named_replica("gpu-3")
    try:
        cfg = ProxyConfig(
            upstream_base_url=url1,
            upstream_base_urls=[url1, url2, url3],
            host="127.0.0.1",
            port=0,
        )
        with CtxirProxyServer(cfg) as proxy:
            # Multi-turn conversation with rotating volatile request_ids must pin to ONE replica!
            h1, b1 = _post_chat(
                proxy.base_url,
                [
                    {"role": "system", "content": "Fleet SRE policy.\nrequest_id: req-1"},
                    {"role": "user", "content": "Turn 1"},
                ],
            )
            h2, b2 = _post_chat(
                proxy.base_url,
                [
                    {"role": "system", "content": "Fleet SRE policy.\nrequest_id: req-2"},
                    {"role": "user", "content": "Turn 1"},
                    {"role": "assistant", "content": "Reply 1"},
                    {"role": "user", "content": "Turn 2"},
                ],
            )
            assert h1["x-ctxir-affinity-key"] == h2["x-ctxir-affinity-key"]
            assert h1["x-ctxir-target-replica"] == h2["x-ctxir-target-replica"]
            assert b1["replica"] == b2["replica"]

            # Upstream received X-Ctxir-Affinity-Key & X-Ctxir-Stable-Prefix-Hash
            all_hits = hits1 + hits2 + hits3
            assert len(all_hits) == 2
            assert all_hits[0]["headers"]["x-ctxir-affinity-key"] == h1["x-ctxir-affinity-key"]

            # Spread multiple distinct tenants across replicas
            seen_replicas = {b1["replica"]}
            for tid in range(12):
                _, body = _post_chat(
                    proxy.base_url,
                    [
                        {"role": "system", "content": f"Distinct tenant {tid} rules."},
                        {"role": "user", "content": "Ping"},
                    ],
                )
                seen_replicas.add(body["replica"])
            assert len(seen_replicas) >= 2

            with urllib.request.urlopen(f"{proxy.base_url}/metrics/prometheus", timeout=5) as pr:
                prom = pr.read().decode("utf-8")
            assert "ctxir_proxy_requests_by_replica_total{" in prom
            assert "ctxir_proxy_failover_events_total 0" in prom

        # Automatic failover when primary replica is down
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            dead_port = sock.getsockname()[1]
        dead_url = f"http://127.0.0.1:{dead_port}"

        # Pick a key whose HRW #1 is dead_url so failover is guaranteed to trigger!
        chosen_prompt = None
        for i in range(50):
            prompt = f"Failover test prompt {i}"
            # Compute key via ContextFrame to be exact
            key = (
                ctxir.ContextFrame()
                .with_pinned_prefix("sys-0", prompt)
                .fork_through("memory_slice")
                .root_prefix_hash()
            )
            assert key is not None
            if rank_replicas_hrw(key, [dead_url, url1])[0] == dead_url:
                chosen_prompt = prompt
                break
        assert chosen_prompt is not None

        fo_cfg = ProxyConfig(
            upstream_base_url=dead_url,
            upstream_base_urls=[dead_url, url1],
            host="127.0.0.1",
            port=0,
        )
        with CtxirProxyServer(fo_cfg) as fo_proxy:
            fh, fb = _post_chat(
                fo_proxy.base_url,
                [
                    {"role": "system", "content": chosen_prompt},
                    {"role": "user", "content": "Recover!"},
                ],
            )
            assert fb["replica"] == "gpu-1"
            assert fh["x-ctxir-target-replica"] == url1
            with urllib.request.urlopen(f"{fo_proxy.base_url}/metrics", timeout=5) as mr:
                metrics = json.loads(mr.read().decode("utf-8"))
            assert metrics["failover_events"] == 1
    finally:
        for s in (s1, s2, s3):
            s.shutdown()
            s.server_close()


def test_proxy_config_from_env_upstreams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CTXIR_UPSTREAMS", "http://gpu-1:8000, http://gpu-2:8000 ")
    cfg = ProxyConfig.from_env()
    assert cfg.effective_upstreams() == ["http://gpu-1:8000", "http://gpu-2:8000"]
    assert cfg.upstream_base_url == "http://gpu-1:8000"
