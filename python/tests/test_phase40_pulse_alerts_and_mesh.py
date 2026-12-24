"""Phase 40 tests: ctxir-pulse Prometheus/alert routing/time-windows & ctxir-mesh KV-affinity router."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ctxir import (
    CtxirPulseServer,
    MeshClusterRouter,
    MeshNode,
    PulseConfig,
)


def test_pulse_prometheus_time_windows_and_outbound_alert_routing() -> None:
    received_alerts: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _AlertSink(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n)
            with lock:
                received_alerts.append(json.loads(raw.decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

    sink = ThreadingHTTPServer(("127.0.0.1", 0), _AlertSink)
    threading.Thread(target=sink.serve_forever, daemon=True).start()

    try:
        cfg = PulseConfig(
            host="127.0.0.1",
            port=0,
            db_path=":memory:",
            alert_webhook_url=f"http://127.0.0.1:{sink.server_address[1]}/alert",
            alert_min_hit_ratio=0.5,
        )
        with CtxirPulseServer(cfg) as pulse:
            now = time.time()
            # 1. Record one old event (48h ago) and one recent degraded event (hit_ratio 0.15 < 0.5)
            pulse.store.record_audit_event(
                {
                    "ts_epoch": now - 48 * 3600,
                    "tenant": "legacy-team",
                    "model": "gpt-4o",
                    "input_tokens": 1000,
                    "hit_ratio": 0.9,
                    "est_cost_usd": 0.01,
                    "est_savings_usd": 0.05,
                },
                cluster="eu-west-1",
            )

            req = urllib.request.Request(
                f"{pulse.base_url}/ingest/audit",
                data=json.dumps(
                    {
                        "tenant": "hot-team",
                        "model": "claude-sonnet-4",
                        "input_tokens": 2000,
                        "hit_ratio": 0.15,
                        "est_cost_usd": 0.02,
                        "est_savings_usd": 0.002,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Ctxir-Cluster": "us-east-1"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 202

            # Wait briefly for outbound degraded-hit-ratio alert webhook
            for _ in range(30):
                with lock:
                    if received_alerts:
                        break
                time.sleep(0.05)

            with lock:
                assert len(received_alerts) >= 1
                assert received_alerts[0]["event"] == "cache_hit_degraded"
                assert "15.0%" in received_alerts[0]["text"]

            # 2. Verify ?since_hours=24 excludes the 48h-old event
            with urllib.request.urlopen(f"{pulse.base_url}/api/summary?since_hours=24", timeout=5) as resp:
                s24 = json.loads(resp.read().decode("utf-8"))
            assert s24["total_events"] == 1
            assert s24["tenants"][0]["tenant"] == "hot-team"

            # 3. Verify /metrics/prometheus exposes org FinOps gauges
            with urllib.request.urlopen(f"{pulse.base_url}/metrics/prometheus", timeout=5) as resp:
                prom = resp.read().decode("utf-8")
            assert "ctxir_pulse_events_total 2" in prom
            assert 'ctxir_pulse_tenant_cost_usd{tenant="hot-team"}' in prom
            assert "ctxir_pulse_total_savings_usd" in prom
    finally:
        sink.shutdown()
        sink.server_close()


def test_ctxir_mesh_region_affinity_load_shedding_and_autoscaling() -> None:
    mesh = MeshClusterRouter(prefix_ttl_seconds=120.0)
    mesh.register_node(MeshNode("us-a", "http://10.0.1.1:8000", region="us-east", kv_cache_utilization=0.30))
    mesh.register_node(MeshNode("us-b", "http://10.0.1.2:8000", region="us-east", kv_cache_utilization=0.35))
    mesh.register_node(MeshNode("eu-a", "http://10.0.2.1:8000", region="eu-west", kv_cache_utilization=0.20))

    prefix = "blake3-prefix-enterprise-agent-99"

    # 1. Deterministic regional HRW stickiness
    d1 = mesh.route(prefix, preferred_region="us-east")
    d2 = mesh.route(prefix, preferred_region="us-east")
    assert d1.node_id == d2.node_id
    assert d1.region == "us-east"
    assert d1.region_matched is True
    assert d1.prefix_warm_on_node is False
    assert d2.prefix_warm_on_node is True
    assert d1.spilled_over is False

    # 2. Saturate primary node -> gracefully spills over to #2 HRW node in same region
    mesh.update_node_load(d1.node_id, kv_cache_utilization=0.95)
    d3 = mesh.route(prefix, preferred_region="us-east", max_utilization=0.90)
    assert d3.node_id != d1.node_id
    assert d3.region == "us-east"
    assert d3.spilled_over is True
    assert d3.hrw_rank == 1

    # 3. High cluster KV pressure triggers KEDA/HPA scale_up recommendation
    mesh.update_node_load("us-a", kv_cache_utilization=0.92)
    mesh.update_node_load("us-b", kv_cache_utilization=0.88)
    mesh.update_node_load("eu-a", kv_cache_utilization=0.85)
    up = mesh.evaluate_scaling(scale_up_kv_utilization=0.80, min_replicas=1, max_replicas=10)
    assert up.action == "scale_up"
    assert up.desired_replicas > up.current_healthy_replicas
    assert up.hot_prefix_count == 1

    # 4. Low fleet utilization recommends scale_down (respecting min_replicas)
    mesh.update_node_load("us-a", kv_cache_utilization=0.10, in_flight=1)
    mesh.update_node_load("us-b", kv_cache_utilization=0.12, in_flight=1)
    mesh.update_node_load("eu-a", kv_cache_utilization=0.08, in_flight=0)
    down = mesh.evaluate_scaling(scale_down_kv_utilization=0.25, min_replicas=2, max_replicas=10)
    assert down.action == "scale_down"
    assert down.desired_replicas == 2

    # 5. Prometheus exposition for K8s / KEDA
    prom = mesh.to_prometheus_metrics()
    assert "ctxir_mesh_nodes_healthy 3" in prom
    assert "ctxir_mesh_desired_replicas 2" in prom
    assert 'ctxir_mesh_node_kv_utilization{node="us-a",region="us-east",pool="default"}' in prom
