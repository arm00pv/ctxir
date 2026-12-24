# Publishing & Distribution Guide for `ctxir`

This guide covers the exact registration steps to publish `ctxir` across every major developer registry, IDE marketplace, and OS package manager — leveraging the automated artifacts built on every `v*` Git tag (`sdist`, `cp310-abi3` wheels, standalone Rust `ctxir`/`ctxir-proxy` archives, `.vsix` extension package, `SHA256SUMS.txt`, GHCR Docker image, and GHCR OCI Helm chart).

### Pre-Wired GitHub Actions Release Switches (`v*` Tags)

| Target | Repo Variable (`Actions → Variables`) | Required Secret / Auth | Workflow |
| --- | --- | --- | --- |
| **GitHub Release** (wheels, binaries, `.vsix`, `SHA256SUMS.txt`) | Always ON | `GITHUB_TOKEN` (automatic) | `.github/workflows/release.yml` |
| **GHCR Docker + Helm OCI** | `ENABLE_GHCR_PUBLISH=true` (enabled) | `GITHUB_TOKEN` (automatic) | `.github/workflows/publish-ghcr.yml` |
| **PyPI** (`ctxir`) | `ENABLE_PYPI_PUBLISH=true` | OIDC Trusted Publisher (env `pypi`) | `.github/workflows/release.yml` |
| **npm** (`@ctxir/sdk`) | `ENABLE_NPM_PUBLISH=true` | `NPM_TOKEN` (+ OIDC `--provenance`) | `.github/workflows/release.yml` |
| **crates.io** (`ctxir-core`, `ctxir-cli`, `ctxir-proxy`) | `ENABLE_CRATES_PUBLISH=true` | `CARGO_REGISTRY_TOKEN` | `.github/workflows/release.yml` |
| **VS Code Marketplace** (`ctxir-vscode`) | `ENABLE_VSCE_PUBLISH=true` | `VSCE_PAT` | `.github/workflows/release.yml` |
| **Open VSX** (Cursor / Windsurf / VSCodium) | `ENABLE_OVSX_PUBLISH=true` | `OVSX_PAT` | `.github/workflows/release.yml` |
| **Homebrew Tap & Scoop Bucket** (`arm00pv/homebrew-tap`, `arm00pv/scoop-bucket`) | `ENABLE_TAP_PUBLISH=true` | `TAP_GITHUB_TOKEN` (PAT with `contents: write` on tap/bucket repos) | `.github/workflows/release.yml` |

---

## 1. PyPI (`pip install ctxir`) — **Already Pre-Wired via OIDC!**
`.github/workflows/release.yml` already has a `publish_pypi` job using **PyPI Trusted Publishing** (no long-lived API tokens required).

1. Create a PyPI account at [pypi.org](https://pypi.org) (enable 2FA).
2. Go to **Your Account → Publishing → Add a new pending publisher**:
   - **PyPI Project Name**: `ctxir`
   - **Owner**: `arm00pv`
   - **Repository name**: `ctxir`
   - **Workflow name**: `release.yml`
   - **Environment name**: `pypi`
3. In GitHub (`arm00pv/ctxir` → **Settings → Environments**), create an environment named `pypi`.
4. In **Settings → Secrets and variables → Actions → Variables**, set `ENABLE_PYPI_PUBLISH = true`.
5. Push the next `v*` tag — GitHub Actions automatically builds and publishes Linux/Windows `abi3-py310` wheels + `sdist` to PyPI.

---

## 2. npm (`npm install @ctxir/sdk`)
The zero-dependency TypeScript SDK lives in `sdks/ts/`.

1. Create an npm account at [npmjs.com](https://www.npmjs.com) (enable 2FA) and create the `@ctxir` organization/scope (free for public packages) or use `@arm00pv/ctxir-sdk`.
2. Generate a **Granular Access Token** (Read & Write for `@ctxir/sdk`), or enable npm Provenance (`--provenance`) with GitHub Actions `id-token: write`.
3. Add the token to GitHub Actions Secrets as `NPM_TOKEN`.
4. First manual publish (or automate in a tag workflow):
   ```bash
   cd sdks/ts
   npm install -D typescript
   npm run build
   npm publish --access public --provenance
   ```

---

## 3. crates.io (`cargo install ctxir-cli ctxir-proxy` / `cargo add ctxir-core`)
1. Log in at [crates.io](https://crates.io) with your GitHub account and verify your email.
2. Create an API token (**Account Settings → API Tokens**, scope `publish-new` + `publish-update`) and store it in GitHub Secrets as `CARGO_REGISTRY_TOKEN`.
3. Publish in workspace dependency order (core first, then binaries):
   ```bash
   cargo publish -p ctxir-core
   cargo publish -p ctxir-cli
   cargo publish -p ctxir-proxy
   ```

---

## 4. VS Code Marketplace & Open VSX Registry (`extensions/vscode/`)
Publishing to **both** marketplaces covers VS Code **and** Cursor / Windsurf / VSCodium / Antigravity!

### A. Visual Studio Code Marketplace (Microsoft)
1. Create an Azure DevOps organization at [dev.azure.com](https://dev.azure.com) (free).
2. Create a Personal Access Token (PAT) with **Organization: All accessible organizations** and **Scope: Marketplace → Manage**.
3. Create a publisher (e.g. `arm00pv`) at [marketplace.visualstudio.com/manage](https://marketplace.visualstudio.com/manage).
4. Package & publish:
   ```bash
   cd extensions/vscode
   npm install
   npm run build
   npx @vscode/vsce package --no-dependencies
   npx @vscode/vsce publish -p <AZURE_DEVOPS_PAT>
   ```

### B. Open VSX Registry (Cursor, Windsurf, VSCodium, Eclipse Theia)
1. Sign in with GitHub at [open-vsx.org](https://open-vsx.org), accept the Eclipse Publisher Agreement, and claim namespace `arm00pv`.
2. Generate an Open VSX Access Token (**Settings → Access Tokens**).
3. Publish the exact same `.vsix`:
   ```bash
   npx ovsx publish ctxir-vscode-*.vsix -p <OPEN_VSX_TOKEN>
   ```
4. Store `VSCE_PAT` and `OVSX_PAT` as GitHub Secrets to automate publishing on every `v*` tag!

---

## 5. OS Package Managers (Homebrew, Winget, Scoop, Chocolatey, AUR, Nix)

| Package Manager | Target OS | Registration / Publishing Process | Approval Time |
| :--- | :--- | :--- | :--- |
| **Homebrew Tap** | macOS / Linux | Create public repo `arm00pv/homebrew-tap` with `Formula/ctxir.rb` pointing at our GitHub Release `.tar.gz` + SHA256. Users run `brew install arm00pv/tap/ctxir`. | **Instant** (self-hosted tap; later can submit to `homebrew-core`) |
| **Scoop Bucket** | Windows | Create public repo `arm00pv/scoop-bucket` with `bucket/ctxir.json` pointing at our GitHub Release `.zip` + SHA256. Users run `scoop bucket add arm00pv ... && scoop install ctxir`. | **Instant** |
| **Winget** | Windows | Install `wingetcreate` (`winget install Microsoft.WingetCreate`), run `wingetcreate new <github-release-zip-url>` to submit an automated PR to `microsoft/winget-pkgs`. Users run `winget install arm00pv.ctxir`. | ~1–3 days (automated CI bot review) |
| **Chocolatey** | Windows | Register at [community.chocolatey.org](https://community.chocolatey.org), create a `.nuspec` + `chocolateyinstall.ps1` downloading the GitHub Release zip, run `choco pack && choco push`. | ~1–7 days (first package moderation; faster after trusted) |
| **AUR** | Arch Linux | Create an SSH-linked account on [aur.archlinux.org](https://aur.archlinux.org) and push a `PKGBUILD` (`ctxir-bin`) pointing at the Linux release tarball. | **Instant** |
| **Snap** | Ubuntu / Linux | Register name `ctxir` on [snapcraft.io](https://snapcraft.io), add `snap/snapcraft.yaml`, run `snapcraft upload --release=stable`. | **Instant** (classic confinement requires review; strict confinement is instant) |

---

## 6. Flatpak / Flathub — Important Caveat!
**Flathub only accepts graphical desktop applications** (apps with a `.desktop` file, AppStream metainfo XML, icons, and a GUI window — pure CLI binaries or headless proxy daemons are rejected by Flathub policy).

- **For `ctxir` CLI / `ctxir-proxy` daemon**: Distribute via **Homebrew (Linux/macOS)**, **AUR**, **Nix**, **Snap**, **GHCR Docker (`ghcr.io/arm00pv/ctxir`)**, and **Helm OCI (`oci://ghcr.io/arm00pv/charts/ctxir-proxy`)**.
- **If you later wrap `ctxir`'s `/ui` Dashboard into a native Desktop App (e.g., Tauri or Electron)**:
  1. Choose a reverse-DNS App ID (e.g. `io.github.arm00pv.Ctxir`).
  2. Add a Flatpak manifest (`io.github.arm00pv.Ctxir.yml`), `.desktop` launcher, 256×256 SVG/PNG icon, and AppStream `.metainfo.xml`.
  3. Test locally with `flatpak-builder --user --install --force-clean build-dir io.github.arm00pv.Ctxir.yml`.
  4. Open a submission PR to [github.com/flathub/flathub](https://github.com/flathub/flathub) against the `new-pr` branch (~1–2 weeks review).
