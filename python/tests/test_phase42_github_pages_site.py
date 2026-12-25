"""Phase 42 tests: zero-dependency GitHub Pages landing site & workflow validation."""

from __future__ import annotations

from pathlib import Path


def test_github_pages_landing_site_and_workflow() -> None:
    root = Path(__file__).resolve().parents[2]
    html = (root / "docs" / "site" / "index.html").read_text(encoding="utf-8")

    # Zero third-party trackers / CDNs
    assert "<script src=\"http" not in html
    assert "google-analytics" not in html

    # Interactive FinOps ROI calculator & all 4 layers present
    for needle in (
        "Interactive KV-Cache FinOps ROI Calculator",
        "monthly-savings",
        "96.6%",
        "3.58x / -88%",
        "2.29x",
        "1.39x / 95%+",
        "ctxir-gate",
        "ctxir-flow",
        "ctxir-vscode",
        "ctxir-desk",
        "ctxir-pulse",
        "ctxir-mesh",
        "brew tap arm00pv/tap",
        "scoop bucket add arm00pv",
    ):
        assert needle in html

    wf = (root / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert "pages: write" in wf
    assert "actions/deploy-pages@v4" in wf
    assert "path: docs/site" in wf
