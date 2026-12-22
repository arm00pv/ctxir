# Changelog

All notable changes to `ctxir` are documented in this file.

## [0.1.0] - 2026-12-22

Initial public release of `ctxir` — Prefix-Cache-Safe Context IR (Rust core + PyO3 Python bindings + CLI + runtime adapters).

### Added
- **Phase 1 — Core Context IR (`ctxir-core` + `ctxir-py`)**: Five strictly ordered cache strata (`PinnedPrefix`, `ToolSet`, `MemorySlice`, `Turn`, `Ephemeral`), canonical JSON/CRLF normalization, cumulative BLAKE3 prefix-hash chains, divergence diagnostics, and `fork()` / `fork_through()`.
- **Phase 2 — Cache-Bust Linter & KV-Cache Simulator**: Static (`lint()`) and sequence (`lint_sequence()`) anti-pattern detectors plus multi-agent LRU `PrefixCacheSimulator`, `PricingModel` presets, and `compare_workloads()`.
- **Phase 3 — Budget Enforcement, Cache-Aware Compaction & Sub-Agent Slicing**: `BudgetPolicy`, `BudgetLedger`, prefix-preserving `CompactionStrategy` (`DropOldestTurns`, `CheckpointBatch`, `SummarizeOldestTurns`, `TruncateToolOutputs`, `PruneMemoryThenTurns`), and `SlicePolicy` / `slice_for_subagent()`.
- **Phase 4 — MCP & Multi-Provider Compilers**: Canonical MCP `tools/list` ingestion (`parse_mcp_tools`, `with_mcp_tools`, `export_mcp_tools`) and wire-ready compilers for OpenAI, Anthropic (4-breakpoint cap + 1h TTL + role coalescing), Gemini, and vLLM/`llm-d` affinity routing headers.
- **Phase 5 — Typed Execution Budgets & Adaptive Model Escalation**: Multi-dimensional `ExecutionBudget` / `ExecutionTracker` and `EscalationRouter` with warm-cache hysteresis, failure/confidence escalation, budget-pressure downgrade, and direct Phase 4 compilation bridge.
- **Phase 6 — IR JSON Snapshots, Calibrated/Pluggable Tokenizers & CLI**: `ContextFrame.to_json()` / `from_json()`, `TokenizerProfile` presets + `TokenCounter` trait + Python callable/`tiktoken` hooks, standalone `ctxir-cli` Rust binary, and `ctxir` / `python -m ctxir` Python CLI.
- **Phase 7 — Live Runtime Adapters & Persistent Research Notes**: `ProviderEndpoint`, `execute_compiled`, `AdaptiveSession`, multi-platform wheel release workflow (`.github/workflows/release.yml`), `AGENTS.md`, and `docs/RESEARCH_NOTES.md`.
- **Phase 8 — Streaming SSE TTFT, Async Runtime, Fan-Out & Telemetry**: `execute_compiled_stream`, `AsyncAdaptiveSession`, `fan_out_subagents` / `async_fan_out_subagents`, and `TraceRecorder` JSONL telemetry.
- **Phase 9 — Multi-Provider SSE/Tool-Calls, `AgentToolLoop` & OTLP Export**: OpenAI/Anthropic/Gemini streaming & tool-call/reasoning normalization, `ToolRegistry`, `AgentToolLoop`, and OpenTelemetry OTLP/JSON export (verified live on `deepseek-v4.1-flash:1214-cloud`).
- **Phase 10 — Drop-In Middleware Auto-Healing & OTLP HTTP Push**: `messages_to_frame`, `ContextMiddleware` (auto-extracting volatile timestamps/request IDs from legacy `system` prompts into `Ephemeral`), and `TraceRecorder.push_otlp()`.
