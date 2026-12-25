"""Tests for standalone `ctxir-desk` desktop workbench & launcher built on `ctxir >= 1.18.0`."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from ctxir_desk.launcher import DeskWorkbench, main as cli_main, resolve_ui_dir


def test_ui_security_invariants_and_dom_id_contract() -> None:
    ui_dir = resolve_ui_dir()
    html = (ui_dir / "index.html").read_text(encoding="utf-8")
    js = (ui_dir / "app.js").read_text(encoding="utf-8")

    # Never persist API keys to browser storage
    assert "localStorage" not in js
    assert "sessionStorage" not in js

    # Every DOM ID referenced via $("...") in app.js must exist in index.html
    ids = set(re.findall(r'\$\("([^"]+)"\)', js))
    assert ids
    for dom_id in ids:
        assert f'id="{dom_id}"' in html, f"Missing id={dom_id!r} in index.html"


def test_desk_workbench_serves_ui_and_live_proxy_inspect_with_compaction_preview() -> None:
    with DeskWorkbench(upstream="http://127.0.0.1:11434", proxy_port=0, ui_port=0) as desk:
        # Static UI serves index.html & app.js
        with urllib.request.urlopen(desk.ui_url, timeout=5.0) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "ctxir-desk" in html and "kpi-spillover" in html

        # Embedded proxy responds to /health, /metrics, and /ui/inspect with CORS
        with urllib.request.urlopen(f"{desk.proxy_url}/health", timeout=5.0) as resp:
            assert resp.status == 200
            assert resp.headers.get("Access-Control-Allow-Origin") == "*"

        req = urllib.request.Request(
            f"{desk.proxy_url}/ui/inspect",
            data=json.dumps(
                {
                    "path": "/v1/chat/completions",
                    "compact_preview": True,
                    "body": {
                        "model": "gpt-4o",
                        "messages": [
                            {"role": "system", "content": "You are a helpful bot.\nrequest_id: r-99\n"},
                            {"role": "user", "content": "Hi"},
                        ],
                    },
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data.get("auto_healed") is True
            assert "request_id: r-99" in (data.get("extracted_volatile_lines") or [])


def test_cli_smoke_test_succeeds() -> None:
    assert cli_main(["--smoke-test"]) == 0
