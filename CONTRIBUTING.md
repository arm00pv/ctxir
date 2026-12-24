# Contributing to `ctxir`

Thank you for contributing to `ctxir`! Every layer of the `ctxir-*` platform is built around deterministic KV-cache safety, minimal footprint, and cross-OS reliability.

## Architectural Invariants
1. **Keep runtime dependencies minimal**:
   - `crates/ctxir-core` and `crates/ctxir-cli` must remain limited to `blake3`, `serde`, `serde_json`, and `thiserror`.
   - Python `ctxir`, TypeScript `@ctxir/sdk`, and VS Code `extensions/vscode` must keep **0 runtime third-party dependencies**.
2. **Preserve 5-stratum monotonicity**: `PinnedPrefix → ToolSet → MemorySlice → Turn → Ephemeral` must remain deterministic and byte-identical across compilers and platforms.
3. **Zero PII leakage**: Telemetry, Prometheus metrics, `/admin/*` endpoints, and `--audit-log` JSONL must never emit raw prompts, responses, or secrets.

## Local Development & Verification

```bash
# 1. Rust checks & tests
cargo clippy --workspace --exclude ctxir-py --all-targets -- -D warnings
cargo test -p ctxir-core -p ctxir-cli -p ctxir-proxy

# 2. Build Python extension (requires Rust + Python >=3.10 + maturin)
python -m pip install -e . --no-build-isolation
pytest -v

# 3. TypeScript SDK & VS Code extension tests (Node >=22)
node --test sdks/ts/test/client.test.ts sdks/ts/test/flow.test.ts
node --test extensions/vscode/test/proxyService.test.ts
```

## Pull Request Checklist
- All Rust, Python, and Node tests pass locally.
- New features include unit/E2E tests under `python/tests/` (and Rust tests if touching `crates/`).
- No secrets, `.env` files, or private artifacts are included.
