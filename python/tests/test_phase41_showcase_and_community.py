"""Phase 41 tests: full-stack showcase verification, community trust files, and v1.15.0 sync."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_full_stack_showcase_runs_end_to_end() -> None:
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, str(root / "examples" / "phase41_full_stack_showcase.py")],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    out = proc.stdout
    assert "ctxir Full-Stack Ecosystem Showcase" in out
    assert "ctxir-gate" in out and "FAIL" in out
    assert "ctxir-flow" in out and "root_preserved=True" in out and "gate_passed=True" in out
    assert "ctxir-pulse" in out and "central_policy_push_ok=True" in out
    assert "ctxir-mesh" in out and "HPA advice=scale_up" in out


def test_community_trust_files_and_v1150_version() -> None:
    import ctxir

    assert ctxir.__version__ >= "1.15.0"
    root = Path(__file__).resolve().parents[2]
    sec = (root / "SECURITY.md").read_text(encoding="utf-8")
    assert "Private Vulnerability Reporting" in sec
    assert "HMAC-SHA256" in sec

    contrib = (root / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "0 runtime third-party dependencies" in contrib

    assert (root / ".github" / "ISSUE_TEMPLATE" / "bug_report.yml").exists()
    assert (root / ".github" / "ISSUE_TEMPLATE" / "feature_request.yml").exists()
