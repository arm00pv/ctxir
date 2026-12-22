"""Phase 18: Built-in CLI Self-Updater (`ctxir update`).

Checks GitHub Releases (anonymous for public repos, or via `GITHUB_TOKEN` / `GH_TOKEN`
for private repos), selects the matching `cp310-abi3` wheel (or sdist fallback) for the
host OS/architecture, and upgrades the installed package in place via `pip`.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_GITHUB_REPO = "arm00pv/ctxir"


@dataclass(frozen=True)
class UpdateCheck:
    current_version: str
    latest_version: str
    update_available: bool
    asset_name: str | None
    download_url: str | None
    release_url: str | None


def parse_version_tuple(version: str) -> tuple[int, ...]:
    """Parse a semantic version string (`'v0.7.0'` or `'0.7.0'`) into comparable ints."""
    clean = version.strip().lstrip("vV")
    parts: list[int] = []
    for token in clean.split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if digits:
            parts.append(int(digits))
        else:
            break
    return tuple(parts) or (0,)


def select_wheel_asset(
    assets: Sequence[dict[str, Any]],
    *,
    system: str | None = None,
    machine: str | None = None,
) -> dict[str, Any] | None:
    """Pick the best `cp310-abi3` wheel for `(system, machine)`, falling back to `.tar.gz` sdist."""
    os_name = (system or platform.system()).lower()
    arch = (machine or platform.machine()).lower()

    wheels = [a for a in assets if str(a.get("name", "")).endswith(".whl")]

    def _matches(name: str, needles: Sequence[str]) -> bool:
        low = name.lower()
        return all(n in low for n in needles)

    if os_name == "windows":
        preferred = ["win_amd64"] if arch in ("amd64", "x86_64", "x64") else ["win"]
    elif os_name == "darwin":
        preferred = ["macosx", "arm64"] if arch in ("arm64", "aarch64") else ["macosx"]
    else:
        preferred = ["manylinux", "x86_64"] if arch in ("x86_64", "amd64") else ["manylinux"]

    for asset in wheels:
        name = str(asset.get("name", ""))
        if _matches(name, preferred):
            return asset

    # Broad OS match (e.g. universal macOS or generic manylinux wheel)
    os_tag = "win" if os_name == "windows" else ("macosx" if os_name == "darwin" else "linux")
    for asset in wheels:
        if os_tag in str(asset.get("name", "")).lower():
            return asset

    # Fallback to source distribution (.tar.gz)
    for asset in assets:
        if str(asset.get("name", "")).endswith(".tar.gz"):
            return asset
    return None


def _default_fetch_json(url: str, headers: dict[str, str]) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=20) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


def check_for_update(
    *,
    current_version: str | None = None,
    repo: str = DEFAULT_GITHUB_REPO,
    target_version: str | None = None,
    token: str | None = None,
    fetcher: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
    system: str | None = None,
    machine: str | None = None,
) -> UpdateCheck:
    """Query GitHub Releases for the latest (or specified) `ctxir` release."""
    if current_version is None:
        from ctxir import __version__

        current_version = __version__

    if target_version:
        tag = target_version if target_version.startswith("v") else f"v{target_version}"
        url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    else:
        url = f"https://api.github.com/repos/{repo}/releases/latest"

    auth_token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"ctxir/{current_version}",
    }
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    fetch = fetcher or _default_fetch_json
    release = fetch(url, headers)
    latest_tag = str(release.get("tag_name") or current_version)
    latest_ver = latest_tag.lstrip("vV")
    assets = release.get("assets") if isinstance(release.get("assets"), list) else []
    asset = select_wheel_asset(assets, system=system, machine=machine)

    # Prefer API asset URL when authenticated (required for private GitHub repos)
    dl_url: str | None = None
    asset_name: str | None = None
    if asset is not None:
        asset_name = str(asset.get("name"))
        if auth_token and asset.get("url"):
            dl_url = str(asset["url"])
        elif asset.get("browser_download_url"):
            dl_url = str(asset["browser_download_url"])

    update_avail = parse_version_tuple(latest_ver) > parse_version_tuple(current_version)
    return UpdateCheck(
        current_version=current_version,
        latest_version=latest_ver,
        update_available=update_avail,
        asset_name=asset_name,
        download_url=dl_url,
        release_url=release.get("html_url"),
    )


def perform_update(
    check: UpdateCheck,
    *,
    dry_run: bool = False,
    token: str | None = None,
    python_exe: str | None = None,
) -> list[str]:
    """Download the matched release wheel and install it via `pip install --upgrade`."""
    if not check.download_url or not check.asset_name:
        raise ValueError(
            f"No downloadable wheel or sdist asset found for release {check.latest_version}"
        )

    py = python_exe or sys.executable
    if dry_run:
        return [py, "-m", "pip", "install", "--upgrade", check.download_url]

    auth_token = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    headers = {"User-Agent": f"ctxir/{check.current_version}"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
        headers["Accept"] = "application/octet-stream"

    with tempfile.TemporaryDirectory(prefix="ctxir-update-") as tmp:
        target_path = Path(tmp) / check.asset_name
        req = urllib.request.Request(check.download_url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=60) as resp:
            target_path.write_bytes(resp.read())

        cmd = [py, "-m", "pip", "install", "--upgrade", str(target_path)]
        subprocess.run(cmd, check=True)
        return cmd


__all__ = [
    "DEFAULT_GITHUB_REPO",
    "UpdateCheck",
    "check_for_update",
    "parse_version_tuple",
    "perform_update",
    "select_wheel_asset",
]
