# Agent Working Guide for `ctxir`

Before making changes in this repository, read [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md) first! It contains:
- The complete 7-phase architecture, cache-stratum invariants, and module map
- Real live Ollama verification traces (`127.0.0.1:11434`, `lfm3-omni:latest` / `lfm3-omni:32k`)
- All environment gotchas & past bugs to avoid (git fetch before work, MSVC `vcvars64.bat`, `cmd` `set "VAR=val"` quoting, IPv4 `127.0.0.1` vs IPv6 WSL2 `localhost`, Python 3.13 `.venv`, Anthropic 4-breakpoint & role-coalescing rules, forward warm-cache prediction)
- Exact local build, test, and live-demo commands

## Quick Rules
1. Always `git fetch origin` and check `git status` / `git log --all --oneline -n 5` before starting a new phase.
2. Keep `ctxir-core` and `ctxir-cli` free of heavy external crate dependencies (`blake3`, `serde`, `serde_json`, `thiserror` only).
3. Keep every phase verified with `cargo clippy -- -D warnings`, `cargo test -p ctxir-core`, `maturin develop`, and `pytest -v`.
4. Whenever you discover a new bug, architectural invariant, or benchmark insight, append it to `docs/RESEARCH_NOTES.md` before pushing.
