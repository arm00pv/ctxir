# `ctxir` for VS Code & Cursor

Live KV-cache hit-rate gauge, FinOps cost/savings monitor, interactive prompt prefix-heal inspector, and zero-downtime tenant policy controls for [`ctxir`](https://github.com/arm00pv/ctxir) right inside VS Code, Cursor, Windsurf, and VSCodium.

## Features
- **Live Status Bar Gauge**: Shows real-time simulated KV-cache prefix hit % and today's USD savings (`$(flame) ctxir 94.2% · $0.0042 saved`).
- **Sidebar Telemetry & Tenant Governance**: View active replicas, pricing profile, volatile lines auto-healed, per-tenant token/USD budget utilization, and one-click policy hot-reload.
- **Inspect & Auto-Heal Selection (`ctxir.inspectSelection`)**: Highlight any raw system prompt or OpenAI/Anthropic JSON payload in your editor and preview the prefix-cache-safe healed payload side-by-side (`POST /ui/inspect`).
- **OS Keychain Secret Storage**: Stores optional `X-Ctxir-Api-Key` securely via VS Code `SecretStorage` (never written to `settings.json`).
- **One-Click Local Proxy Launch**: Start `ctxir proxy` or `ctxir-proxy` directly in an integrated terminal.

## Local Development & Packaging
```bash
cd extensions/vscode
npm install
npm run build
npm test
npm run package   # produces ctxir-vscode-1.12.0.vsix
```
Install locally via `code --install-extension ctxir-vscode-1.12.0.vsix`.
