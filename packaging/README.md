# OS Package Manager Manifests (`packaging/`)

Ready-to-publish manifests generated from `v1.13.0`'s cryptographic `SHA256SUMS.txt` using [scripts/generate_manifests.py](../scripts/generate_manifests.py):

| Channel | File | How to Publish |
| --- | --- | --- |
| **Homebrew Tap** (Linux / macOS) | [homebrew/ctxir.rb](homebrew/ctxir.rb) | Copy into `github.com/arm00pv/homebrew-tap/Formula/ctxir.rb` → `brew install arm00pv/tap/ctxir` |
| **Scoop Bucket** (Windows) | [scoop/ctxir.json](scoop/ctxir.json) | Copy into `github.com/arm00pv/scoop-bucket/bucket/ctxir.json` → `scoop install ctxir` |
| **Winget** (Windows) | [winget/arm00pv.ctxir.yaml](winget/arm00pv.ctxir.yaml) | Submit via PR to `microsoft/winget-pkgs` → `winget install arm00pv.ctxir` |
| **Arch Linux AUR** | [aur/PKGBUILD](aur/PKGBUILD) | Push to `aur.archlinux.org/ctxir-bin.git` (`makepkg --printsrcinfo > .SRCINFO`) |
| **Flatpak / Flathub** (`ctxir-desk` GUI) | [flatpak/io.github.arm00pv.CtxirDesk.metainfo.xml](flatpak/io.github.arm00pv.CtxirDesk.metainfo.xml) & [.desktop](flatpak/io.github.arm00pv.CtxirDesk.desktop) | AppStream + desktop entry prepared for the Tauri desktop GUI app (`ctxir-desk`) |

## Regenerate on a New Release Tag

```bash
gh release download v1.13.0 -p SHA256SUMS.txt
python scripts/generate_manifests.py --version 1.13.0 --checksums-file SHA256SUMS.txt
```
