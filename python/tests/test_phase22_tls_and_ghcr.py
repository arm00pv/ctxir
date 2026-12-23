"""Phase 22 (v1.1.0) tests: TLS health parity, UI TLS badge, and GHCR/version consistency."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import ctxir
from ctxir import CtxirProxyServer, ProxyConfig


def test_python_proxy_health_reports_tls_enabled_and_ui_badge() -> None:
    assert ctxir.parse_version_tuple(ctxir.__version__) >= (1, 1, 0)
    cfg = ProxyConfig(upstream_base_url="http://127.0.0.1:11434", host="127.0.0.1", port=0)
    with CtxirProxyServer(cfg) as proxy:
        with urllib.request.urlopen(f"{proxy.base_url}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["version"] == ctxir.__version__
        assert health["tls_enabled"] is True

        with urllib.request.urlopen(f"{proxy.base_url}/ui", timeout=5) as ui_resp:
            html = ui_resp.read().decode("utf-8")
        assert "tls_enabled" in html


def test_v110_manifest_and_ghcr_image_tags_stay_in_sync() -> None:
    root = Path(__file__).resolve().parents[2]
    ver = ctxir.__version__
    cargo_toml = (root / "Cargo.toml").read_text(encoding="utf-8")
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    compose = (root / "deploy" / "docker-compose.yml").read_text(encoding="utf-8")
    k8s = (root / "deploy" / "k8s-sidecar.yaml").read_text(encoding="utf-8")

    assert f'version = "{ver}"' in cargo_toml
    assert f'version = "{ver}"' in pyproject
    assert f"ghcr.io/arm00pv/ctxir:{ver}" in compose
    assert f"ghcr.io/arm00pv/ctxir:{ver}" in k8s
