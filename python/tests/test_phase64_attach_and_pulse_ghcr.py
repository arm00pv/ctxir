"""Phase 64 tests: `ctxir attach` harness configurator & `ctxir-pulse` GHCR/OCI Helm publishing."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from ctxir import SUPPORTED_FORMATS, SUPPORTED_TARGETS, build_attach_plan, render_attach_output
from ctxir.cli import main as cli_main


def test_attach_plan_covers_all_targets_and_output_formats() -> None:
    for target in SUPPORTED_TARGETS:
        plan = build_attach_plan(
            target,
            proxy_url="http://127.0.0.1:8787",
            pulse_url="http://127.0.0.1:8790/ingest/otlp",
            probe_ollama=False,
        )
        assert plan.target == target
        assert "--otlp-endpoint http://127.0.0.1:8790/ingest/otlp" in plan.proxy_command
        assert "--inject-stream-usage" in plan.proxy_command
        assert plan.env_vars

        for fmt in SUPPORTED_FORMATS:
            rendered = render_attach_output(plan, fmt=fmt)
            assert rendered.strip()
            if fmt == "json":
                parsed = json.loads(rendered)
                assert parsed["target"] == target
            elif fmt == "bash":
                assert "export " in rendered
            elif fmt == "powershell":
                assert "$env:" in rendered

    with pytest.raises(ValueError):
        build_attach_plan("unknown-harness", probe_ollama=False)


def test_attach_auto_detects_ollama_local_and_cloud_models_for_hybrid_spillover() -> None:
    class _OllamaTagsStub(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps(
                {
                    "models": [
                        {"name": "lfm3:latest"},
                        {"name": "deepseek-v4.1-flash:1214-cloud"},
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _OllamaTagsStub)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        plan = build_attach_plan("ollama", ollama_url=url, probe_ollama=True)
        assert plan.recommended_local_model == "lfm3:latest"
        assert plan.recommended_cloud_model == "deepseek-v4.1-flash:1214-cloud"
        assert "--spillover-above-tokens 3000" in plan.proxy_command
        assert "--fallback-model deepseek-v4.1-flash:1214-cloud" in plan.proxy_command
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3.0)


def test_cli_attach_json_and_pulse_ghcr_workflow_contract(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["attach", "claude-code", "--format", "json", "--no-probe"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["env_vars"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"

    root = Path(__file__).resolve().parents[2]
    wf = (root / "packages" / "ctxir-pulse" / ".github" / "workflows" / "publish-ghcr.yml").read_text(encoding="utf-8")
    assert "docker push" in wf
    assert "helm push" in wf
    assert "oci://ghcr.io" in wf
