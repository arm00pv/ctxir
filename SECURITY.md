# Security Policy

## Supported Versions

Security fixes are backported to the latest minor release series (`1.x`).

| Version | Supported |
| --- | --- |
| `1.15.x` | Yes |
| `< 1.15` | Upgrade to latest `1.x` |

## Built-In Security & Privacy Guarantees
- **Zero-dependency attack surface**: `ctxir-core` and `ctxir-cli` rely on only 4 audited Rust crates (`blake3`, `serde`, `serde_json`, `thiserror`); Python `ctxir`, TypeScript `@ctxir/sdk`, and VS Code `ctxir-vscode` ship with **zero third-party runtime dependencies**.
- **Automated RUSTSEC auditing**: Every commit runs `cargo audit --deny warnings` in GitHub Actions CI.
- **Zero-PII Governance & Telemetry**: `--audit-log` (JSONL), `/health`, `/metrics`, `/admin/policy`, `/admin/tenants`, and `ctxir-pulse` enforce metadata-only allowlists and never log or store prompt contents, response bodies, or API credentials.
- **Constant-Time Authentication & Signatures**: Inbound proxy/control-plane keys (`X-Ctxir-Api-Key`) and outbound/inbound webhooks (`X-Ctxir-Signature-256`, FIPS 180-4 / RFC 2104 HMAC-SHA256) use constant-time comparison.
- **In-Memory UI & OS Keychain Secrets**: Built-in `/ui` dashboards and `ctxir-desk` keep admin keys strictly in DOM memory (never `localStorage`/`sessionStorage`); `ctxir-vscode` stores keys exclusively in VS Code `context.secrets` (OS Keychain).

## Reporting a Vulnerability
Please **do not** open a public GitHub issue for security vulnerabilities.
Instead, use **GitHub Private Vulnerability Reporting** (`Security → Advisories → Report a vulnerability` on `arm00pv/ctxir`). You will receive an acknowledgement within 48 hours and a remediation timeline once reproduced.
