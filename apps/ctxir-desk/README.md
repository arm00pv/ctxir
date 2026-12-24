# `ctxir-desk` — Native Desktop Workbench (Tauri v2 + Flatpak)

`ctxir-desk` is Layer 2 Product #3 in the `ctxir-*` ecosystem: a lightweight, cross-platform desktop workbench wrapping the zero-dependency Rust `ctxir-proxy` sidecar and an interactive FinOps & KV-cache prompt inspector UI.

Because `ctxir-desk` ships a native GUI window (`.desktop` + AppStream `metainfo.xml`), it unlocks native desktop app stores including **Flathub (Flatpak)**, **Homebrew Cask**, and **Winget**.

## Architecture
- `ui/` — Zero-build-step HTML/CSS/JS desktop shell communicating with `ctxir-proxy` over localhost HTTP (`/health`, `/metrics`, `/admin/tenants`, `/admin/policy/reload`, `/ui/inspect`). Keeps admin API keys strictly in memory (never `localStorage`).
- `src-tauri/tauri.conf.json` — Tauri v2 bundle configuration declaring `ctxir-proxy` as a native sidecar (`externalBin`) for Linux, macOS, and Windows.
- `flatpak/io.github.arm00pv.CtxirDesk.yml` — Flatpak builder manifest referencing `packaging/flatpak/io.github.arm00pv.CtxirDesk.metainfo.xml` and `.desktop`.

## Quick Local Preview (Zero Rust/Tauri Build Required)
1. Start `ctxir-proxy` (or `ctxir proxy`) with CORS enabled for localhost:
   ```bash
   ctxir proxy --upstream http://127.0.0.1:11434 --cors-origin "*"
   ```
2. Open `apps/ctxir-desk/ui/index.html` in any browser (or serve it via `python -m http.server 8090 -d apps/ctxir-desk/ui`).

## Native Desktop Bundle (Tauri v2)
```bash
cargo install tauri-cli --version "^2"
cd apps/ctxir-desk
cargo tauri build
```
