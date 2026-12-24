#!/usr/bin/env python3
"""Generate OS package manager manifests (Homebrew, Scoop, Winget, AUR) from SHA256SUMS.txt.

Usage:
    python scripts/generate_manifests.py --version 1.13.0 --checksums-file SHA256SUMS.txt
    python scripts/generate_manifests.py --version 1.13.0 \
        --linux-sha256 <hex> --windows-sha256 <hex>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_checksums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            out[parts[1].lstrip("*")] = parts[0].lower()
    return out


def render_homebrew_formula(version: str, linux_sha256: str, repo: str = "arm00pv/ctxir") -> str:
    return f'''class Ctxir < Formula
  desc "Prefix-cache-safe Context IR CLI and zero-dependency Rust LLM reverse-proxy sidecar"
  homepage "https://github.com/{repo}"
  version "{version}"
  license "Apache-2.0"

  on_linux do
    url "https://github.com/{repo}/releases/download/v{version}/ctxir-bins-linux-x86_64.tar.gz"
    sha256 "{linux_sha256}"
  end

  def install
    bin.install "ctxir"
    bin.install "ctxir-proxy"
  end

  test do
    assert_match "ctxir", shell_output("#{{bin}}/ctxir --help")
  end
end
'''


def render_scoop_manifest(version: str, windows_sha256: str, repo: str = "arm00pv/ctxir") -> str:
    manifest = {
        "version": version,
        "description": "Prefix-cache-safe Context IR CLI and zero-dependency Rust LLM reverse-proxy sidecar",
        "homepage": f"https://github.com/{repo}",
        "license": "Apache-2.0",
        "architecture": {
            "64bit": {
                "url": f"https://github.com/{repo}/releases/download/v{version}/ctxir-bins-windows-x86_64.zip",
                "hash": windows_sha256,
            }
        },
        "bin": ["ctxir.exe", "ctxir-proxy.exe"],
        "checkver": {"github": f"https://github.com/{repo}"},
        "autoupdate": {
            "architecture": {
                "64bit": {
                    "url": f"https://github.com/{repo}/releases/download/v$version/ctxir-bins-windows-x86_64.zip"
                }
            },
            "hash": {"url": f"https://github.com/{repo}/releases/download/v$version/SHA256SUMS.txt"},
        },
    }
    return json.dumps(manifest, indent=2) + "\n"


def render_winget_manifest(version: str, windows_sha256: str, repo: str = "arm00pv/ctxir") -> str:
    return f"""# yaml-language-server: $schema=https://aka.ms/winget-manifest.singleton.1.6.0.schema.json
PackageIdentifier: arm00pv.ctxir
PackageVersion: {version}
PackageLocale: en-US
Publisher: arm00pv
PublisherUrl: https://github.com/{repo}
PackageName: ctxir
PackageUrl: https://github.com/{repo}
License: Apache-2.0
LicenseUrl: https://github.com/{repo}/blob/main/LICENSE
ShortDescription: Prefix-cache-safe Context IR CLI and zero-dependency Rust LLM reverse-proxy sidecar
Tags:
  - ai
  - llm
  - kv-cache
  - proxy
  - finops
Installers:
  - Architecture: x64
    InstallerType: zip
    NestedInstallerType: portable
    NestedInstallerFiles:
      - RelativeFilePath: ctxir.exe
        PortableCommandAlias: ctxir
      - RelativeFilePath: ctxir-proxy.exe
        PortableCommandAlias: ctxir-proxy
    InstallerUrl: https://github.com/{repo}/releases/download/v{version}/ctxir-bins-windows-x86_64.zip
    InstallerSha256: {windows_sha256.upper()}
ManifestType: singleton
ManifestVersion: 1.6.0
"""


def render_aur_pkgbuild(version: str, linux_sha256: str, repo: str = "arm00pv/ctxir") -> str:
    return f'''# Maintainer: arm00pv <https://github.com/{repo}>
pkgname=ctxir-bin
pkgver={version}
pkgrel=1
pkgdesc="Prefix-cache-safe Context IR CLI and zero-dependency Rust LLM reverse-proxy sidecar"
arch=('x86_64')
url="https://github.com/{repo}"
license=('Apache-2.0')
provides=('ctxir' 'ctxir-proxy')
conflicts=('ctxir')
source=("$pkgname-$pkgver.tar.gz::https://github.com/{repo}/releases/download/v$pkgver/ctxir-bins-linux-x86_64.tar.gz")
sha256sums=('{linux_sha256}')

package() {{
  install -Dm755 "$srcdir/ctxir" "$pkgdir/usr/bin/ctxir"
  install -Dm755 "$srcdir/ctxir-proxy" "$pkgdir/usr/bin/ctxir-proxy"
}}
'''


def generate_all(
    *,
    version: str,
    linux_sha256: str,
    windows_sha256: str,
    out_dir: Path,
    repo: str = "arm00pv/ctxir",
) -> list[Path]:
    written: list[Path] = []
    targets = [
        (out_dir / "homebrew" / "ctxir.rb", render_homebrew_formula(version, linux_sha256, repo)),
        (out_dir / "scoop" / "ctxir.json", render_scoop_manifest(version, windows_sha256, repo)),
        (out_dir / "winget" / "arm00pv.ctxir.yaml", render_winget_manifest(version, windows_sha256, repo)),
        (out_dir / "aur" / "PKGBUILD", render_aur_pkgbuild(version, linux_sha256, repo)),
    ]
    for path, content in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Homebrew, Scoop, Winget, and AUR manifests for ctxir.")
    parser.add_argument("--version", required=True, help="Release version without leading v (e.g. 1.13.0)")
    parser.add_argument("--checksums-file", default=None, help="Path to SHA256SUMS.txt from GitHub Release")
    parser.add_argument("--linux-sha256", default=None, help="SHA-256 of ctxir-bins-linux-x86_64.tar.gz")
    parser.add_argument("--windows-sha256", default=None, help="SHA-256 of ctxir-bins-windows-x86_64.zip")
    parser.add_argument("--out-dir", default="packaging", help="Output directory (default: packaging)")
    parser.add_argument("--repo", default="arm00pv/ctxir", help="GitHub repository slug")
    args = parser.parse_args()

    linux_sha = args.linux_sha256
    windows_sha = args.windows_sha256
    if args.checksums_file:
        sums = parse_checksums(Path(args.checksums_file).read_text(encoding="utf-8"))
        linux_sha = linux_sha or sums.get("ctxir-bins-linux-x86_64.tar.gz")
        windows_sha = windows_sha or sums.get("ctxir-bins-windows-x86_64.zip")

    if not linux_sha or not windows_sha:
        raise SystemExit("Both --linux-sha256 and --windows-sha256 (or --checksums-file) are required")

    files = generate_all(
        version=args.version.lstrip("v"),
        linux_sha256=linux_sha,
        windows_sha256=windows_sha,
        out_dir=Path(args.out_dir),
        repo=args.repo,
    )
    for f in files:
        print(f"Generated {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
