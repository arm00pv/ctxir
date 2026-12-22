"""Phase 17 tests: Grafana dashboard PromQL parity, Kubernetes sidecar hardening, & publish hooks."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ctxir
from ctxir import ProxyMetrics

_METRIC_RE = re.compile(r"\b(ctxir_proxy_[a-z0-9_]+)\b")


def test_grafana_dashboard_matches_live_prometheus_metrics() -> None:
    major, minor, _ = (int(x) for x in ctxir.__version__.split(".")[:3])
    assert (major, minor) >= (0, 6)

    root = Path(__file__).resolve().parents[2]
    dashboard = json.loads((root / "deploy" / "grafana-dashboard.json").read_text(encoding="utf-8"))
    assert dashboard["uid"] == "ctxir-proxy-kv-cache"
    assert len(dashboard["panels"]) >= 6

    # Collect every metric emitted by ProxyMetrics.to_prometheus()
    prom_text = ProxyMetrics().to_prometheus()
    emitted_metrics = set(_METRIC_RE.findall(prom_text))
    assert "ctxir_proxy_requests_total" in emitted_metrics
    assert "ctxir_proxy_avg_simulated_cache_hit_ratio" in emitted_metrics

    # Verify every PromQL query in Grafana references only real emitted metrics
    referenced_metrics: set[str] = set()
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            expr = target.get("expr", "")
            found = set(_METRIC_RE.findall(expr))
            assert found, f"panel {panel.get('title')} target missing ctxir_proxy_* metric"
            referenced_metrics |= found

    assert referenced_metrics <= emitted_metrics, (
        f"Grafana references unknown metrics: {referenced_metrics - emitted_metrics}"
    )


def test_kubernetes_sidecar_manifest_and_publish_workflows_hardened() -> None:
    root = Path(__file__).resolve().parents[2]
    k8s = (root / "deploy" / "k8s-sidecar.yaml").read_text(encoding="utf-8")
    assert "runAsNonRoot: true" in k8s
    assert "runAsUser: 10001" in k8s
    assert "readOnlyRootFilesystem: true" in k8s
    assert "allowPrivilegeEscalation: false" in k8s
    assert "path: /health" in k8s
    assert "/metrics/prometheus" in k8s
    assert "http://127.0.0.1:8787/v1" in k8s

    release_wf = (root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "ENABLE_PYPI_PUBLISH" in release_wf
    assert "pypa/gh-action-pypi-publish@release/v1" in release_wf

    ghcr_wf = (root / ".github" / "workflows" / "publish-ghcr.yml").read_text(encoding="utf-8")
    assert "ENABLE_GHCR_PUBLISH" in ghcr_wf
    assert "ghcr.io" in ghcr_wf
