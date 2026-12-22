"""Phase 18 tests: `ctxir update` CLI self-updater, install scripts, & Rust `ctxir-proxy` layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import ctxir
from ctxir import check_for_update, parse_version_tuple, perform_update, select_wheel_asset
from ctxir.cli import main as cli_main


def _sample_release(tag: str = "v0.8.0") -> dict[str, Any]:
    ver = tag.lstrip("v")
    return {
        "tag_name": tag,
        "html_url": f"https://github.com/arm00pv/ctxir/releases/tag/{tag}",
        "assets": [
            {
                "name": f"ctxir-{ver}-cp310-abi3-manylinux_2_34_x86_64.whl",
                "url": "https://api.github.com/repos/arm00pv/ctxir/releases/assets/101",
                "browser_download_url": f"https://github.com/arm00pv/ctxir/releases/download/{tag}/ctxir-{ver}-cp310-abi3-manylinux_2_34_x86_64.whl",
            },
            {
                "name": f"ctxir-{ver}-cp310-abi3-win_amd64.whl",
                "url": "https://api.github.com/repos/arm00pv/ctxir/releases/assets/102",
                "browser_download_url": f"https://github.com/arm00pv/ctxir/releases/download/{tag}/ctxir-{ver}-cp310-abi3-win_amd64.whl",
            },
            {
                "name": f"ctxir-{ver}.tar.gz",
                "url": "https://api.github.com/repos/arm00pv/ctxir/releases/assets/103",
                "browser_download_url": f"https://github.com/arm00pv/ctxir/releases/download/{tag}/ctxir-{ver}.tar.gz",
            },
        ],
    }


def test_version_parsing_and_platform_wheel_selection() -> None:
    major, minor, _ = (int(x) for x in ctxir.__version__.split(".")[:3])
    assert (major, minor) >= (0, 7)
    assert parse_version_tuple("v0.7.0") == (0, 7, 0)
    assert parse_version_tuple("0.10.2") > parse_version_tuple("0.7.0")

    assets = _sample_release("v0.8.0")["assets"]
    win = select_wheel_asset(assets, system="Windows", machine="AMD64")
    lin = select_wheel_asset(assets, system="Linux", machine="x86_64")
    mac_fallback = select_wheel_asset(assets, system="Darwin", machine="arm64")

    assert win is not None and win["name"].endswith("win_amd64.whl")
    assert lin is not None and "manylinux" in lin["name"]
    assert mac_fallback is not None and mac_fallback["name"].endswith(".tar.gz")


def test_check_for_update_and_dry_run_perform_update() -> None:
    seen_calls: list[tuple[str, dict[str, str]]] = []

    def _fake_fetch(url: str, headers: dict[str, str]) -> dict[str, Any]:
        seen_calls.append((url, headers))
        return _sample_release("v0.8.0")

    # Public (unauthenticated) check prefers browser_download_url
    chk = check_for_update(
        current_version="0.7.0",
        token=None,
        fetcher=_fake_fetch,
        system="Linux",
        machine="x86_64",
    )
    assert chk.update_available is True
    assert chk.latest_version == "0.8.0"
    assert chk.asset_name == "ctxir-0.8.0-cp310-abi3-manylinux_2_34_x86_64.whl"
    assert chk.download_url is not None and "releases/download" in chk.download_url

    cmd = perform_update(chk, dry_run=True, python_exe="python3")
    assert cmd[:4] == ["python3", "-m", "pip", "install"]
    assert "--upgrade" in cmd

    # Authenticated (private repo) check prefers GitHub API asset URL
    chk_priv = check_for_update(
        current_version="0.8.0",
        token="ghp_test_token",
        fetcher=_fake_fetch,
        system="Windows",
        machine="AMD64",
    )
    assert chk_priv.update_available is False
    assert chk_priv.download_url == "https://api.github.com/repos/arm00pv/ctxir/releases/assets/102"
    assert seen_calls[-1][1]["Authorization"] == "Bearer ghp_test_token"


def test_cli_update_check_json_and_install_scripts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "ctxir.cli.check_for_update",
        lambda repo="arm00pv/ctxir", target_version=None: check_for_update(
            current_version="0.7.0",
            repo=repo,
            target_version=target_version,
            fetcher=lambda _u, _h: _sample_release("v0.8.0"),
            system="Windows",
            machine="AMD64",
        ),
    )
    rc = cli_main(["update", "--check", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["current_version"] == "0.7.0"
    assert data["latest_version"] == "0.8.0"
    assert data["update_available"] is True

    root = Path(__file__).resolve().parents[2]
    assert (root / "scripts" / "install.sh").exists()
    assert (root / "scripts" / "install.ps1").exists()
    assert (root / "crates" / "ctxir-proxy" / "src" / "main.rs").exists()
