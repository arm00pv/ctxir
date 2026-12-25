# `ctxir-desk` — Native Desktop Workbench (Tauri v2 + Flatpak + Instant Launcher)

[![CI](https://github.com/arm00pv/ctxir-desk/actions/workflows/ci.yml/badge.svg)](https://github.com/arm00pv/ctxir-desk/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Powered by ctxir](https://img.shields.io/badge/powered%20by-ctxir%20%3E%3D1.18.0-orange.svg)](https://github.com/arm00pv/ctxir)

Cross-platform desktop workbench for the **`ctxir`** ecosystem wrapping the zero-dependency `ctxir-proxy` sidecar, live Active Prefix Intelligence KPIs (`PrefixDiffHealer`, epoch tool compaction, TTFT, queue coalescing, local-to-cloud spillover), interactive `/ui/inspect` auto-heal + compaction preview playground, tenant governance, and local `ctxir-flow.trace.v1` trace inspector.

## Instant Launch (Zero Rust/Tauri Build Required)

```bash
pip install "git+https://github.com/arm00pv/ctxir-desk.git"

# Starts embedded ctxir-proxy + opens the ctxir-desk desktop workbench automatically:
ctxir-desk --upstream http://127.0.0.1:11434 --compact-tool-chars 600

# Or enable hybrid local Ollama -> cloud spillover + OTLP push to ctxir-pulse:
ctxir-desk --upstream http://127.0.0.1:11434 \
  --fallback-upstream http://127.0.0.1:11434 \
  --spillover-above-tokens 3000 \
  --fallback-model deepseek-v4.1-flash:1214-cloud \
  --otlp-endpoint http://127.0.0.1:8790/ingest/otlp
```

## Native Desktop Bundle (Tauri v2 + Flatpak)

- `ui/` — Zero-build-step HTML/CSS/JS workbench shell keeping admin API keys strictly in DOM memory (never `localStorage` or `sessionStorage`).
- `src-tauri/` — Tauri v2 native desktop shell declaring `ctxir-proxy` as an `externalBin` sidecar for Windows, macOS, and Linux.
- `flatpak/io.github.arm00pv.CtxirDesk.yml` — Flathub / Flatpak builder manifest.

```bash
cargo install tauri-cli --version "^2"
cargo tauri build
```

## Ecosystem

- **Layer 1 Core Engine & Proxy**: [`arm00pv/ctxir`](https://github.com/arm00pv/ctxir)
- **Layer 2 Multi-Agent Framework**: [`arm00pv/ctxir-flow`](https://github.com/arm00pv/ctxir-flow)
- **Layer 2 PR Regression Gate**: [`arm00pv/ctxir-gate`](https://github.com/arm00pv/ctxir-gate)
- **Layer 2 Desktop Workbench**: [`arm00pv/ctxir-desk`](https://github.com/arm00pv/ctxir-desk)
- **Layer 3 FinOps Control Plane**: [`arm00pv/ctxir-pulse`](https://github.com/arm00pv/ctxir-pulse)
