# Changelog

All notable changes to `ctxir` are documented in this file.

## [1.18.0] - 2026-12-25

Foundation Complete Release — adds automatic hybrid local-to-cloud prefix-aware spillover (`--fallback-upstream`, `--spillover-above-tokens`, `--fallback-model`), `ctxir-pulse` per-tenant USD spend cap & latency anomaly alerting (`--alert-max-tenant-cost-usd`, `--alert-max-latency-ms`), and `ctxir doctor` active-intelligence preflight diagnostics — locking in the complete, zero-dependency `ctxir` foundation ready for downstream Layer 2 frameworks (`ctxir-flow`).

### Added
- **Hybrid Local-to-Cloud Prefix-Aware Spillover** (Rust `ctxir-proxy`, Python `ctxir proxy`, `@ctxir/sdk`):
  - `--fallback-upstream <url>`, `--spillover-above-tokens <n>`, and `--fallback-model <model>` keep short turns free on local Ollama/vLLM while automatically spilling oversized healed contexts (`X-Ctxir-Spillover: context_overflow`) or primary `502`/`503`/`504`/connect outages (`X-Ctxir-Spillover: upstream_error`) to a cloud fallback upstream/model.
  - Verified live on native Windows Ollama (`examples/phase54_hybrid_local_cloud_spillover_demo.py`): 28-token turn stayed local on `lfm3:latest` (`spillover=none`), while a 978-token repo-context turn spilled automatically to `deepseek-v4.1-flash:1214-cloud` in `773ms` (`spillover=context_overflow`).
  - Exposed `spillover_requests_total` (`ctxir_proxy_spillover_requests_total` in Prometheus) and CORS-exposed `X-Ctxir-Spillover` (`spilloverReason` in `@ctxir/sdk`).
- **`ctxir-pulse` Per-Tenant Spend Cap & Latency Anomaly Alerting**:
  - Added `--alert-max-tenant-cost-usd` (`tenant_spend_exceeded`, critical severity, reconciled real-vs-estimated USD) and `--alert-max-latency-ms` (`latency_anomaly`, warning severity, OTLP span duration) outbound alert triggers.
- **`ctxir doctor` Active Prefix Intelligence Preflight**:
  - `ctxir doctor --proxy ...` now inspects `/metrics` for `diff_healed_lines_total`, `compacted_tool_outputs_total`, `spillover_requests_total`, `avg_ttft_ms`, and `real_upstream_cache_hit_ratio`.

## [1.17.1] - 2026-12-25

Multi-Protocol Active Prefix Intelligence & Interactive Developer Tooling Release — extends zero-regex `PrefixDiffHealer` and epoch-pinned tool-output compaction (`--compact-tool-chars`, `--compact-above-tokens`) to Anthropic `/v1/messages` (`tool_result`) and OpenAI `/v1/responses` (`function_call_output`), adds interactive compaction preview in `POST /ui/inspect` & `/ui`, and surfaces live TTFT / diff-healing / compaction / queue-coalescing telemetry across `/ui`, `ctxir-desk`, `@ctxir/sdk`, and `ctxir-vscode`.

### Added
- **Anthropic `/v1/messages` & OpenAI `/v1/responses` Active Prefix Intelligence Parity** (Rust `ctxir-proxy` & Python `ctxir proxy`):
  - Zero-regex `PrefixDiffHealer` now auto-heals mutating lines inside Anthropic `system` (protecting `cache_control: ephemeral` breakpoints) and OpenAI Responses `instructions`.
  - Epoch-pinned tool-output compaction + sticky `--compact-above-tokens` watermark now compact stale oversized Anthropic `tool_result` blocks (both string and text-array content) and OpenAI Responses `function_call_output.output` items losslessly while preserving `tool_use_id`, `call_id`, `is_error`, and structured `function_call`/`tool_use`/`thinking` blocks verbatim.
- **Interactive Compaction Preview in `POST /ui/inspect` & `/ui` Playground**: optional `compact_preview: true` / `compact_tool_chars` / `compact_above_tokens` fields in `/ui/inspect` return `compacted_tools_count` & `compacted_chars_saved` without mutating live proxy state, paired with a live checkbox toggle in the `/ui` playground.
- **Live Active Prefix Intelligence Telemetry Across Every UI & SDK**: added `Diff-Healed Lines`, `Compacted Tools`, `Avg TTFT (ms)`, and `Queue Coalesced` cards/fields across Python & Rust `/ui`, `ctxir-desk`, `@ctxir/sdk` (`diffHealedLines`, `compactedTools`, `queueReordered`), and `ctxir-vscode` (status bar TTFT + Overview sidebar + inspection report).

## [1.17.0] - 2026-12-24

Active Prefix Intelligence Release — turns `ctxir-proxy` from passive regex healing into an active local + cloud KV-cache optimizer with zero-regex dynamic system-prompt healing, sticky `num_ctx` watermark epoch compaction for verbose tool outputs, single-slot prefix-affinity request coalescing for multi-agent local runners, SSE `stream_options.include_usage` injection + measured `avg_ttft_ms`, and end-to-end real upstream FinOps propagation & alerting into `ctxir-pulse`.

### Added
- **Zero-Regex Stateful `PrefixDiffHealer`** (enabled by default; opt-out via `--no-auto-diff-heal` / `CTXIR_NO_AUTO_DIFF_HEAL=1` across Rust `ctxir-proxy` and Python `ctxir proxy`): tracks up to 64 LRU system-prompt templates (`>= 70%` line overlap), discovers *any* mutating harness metadata lines (`Harness step 3 of 10`, `Dirty workspace files: ...`, `Remaining tool budget: ...`) with zero regex rules, and relocates them to `Stratum::Ephemeral` (`X-Ctxir-Diff-Healed-Lines`, `diff_healed_lines_total`). Verified live on Ollama (`lfm3:latest`: **2.29x faster prefill** on warm turns; `deepseek-v4.1-flash:1214-cloud`: **-17.7% cloud wall latency**).
- **Epoch-Pinned Prefix-Safe Tool-Output Compaction & Sticky `num_ctx` Watermark Guard** (`--compact-tool-chars <N>`, `--compact-above-tokens <N>`): deterministically compacts oversized stale `role: "tool"` outputs ONLY at 4-message epoch checkpoints (`[ctxir:compacted ... sha=...]`) once raw incoming prompt tokens exceed `--compact-above-tokens` (monotonic activation on raw input guarantees zero mid-session un-compaction / KV thrashing). Verified live on Ollama (`lfm3:latest`: **-87.5% prompt tokens, 3.58x faster prefill**; `deepseek-v4.1-flash:1214-cloud`: **-88.0% billed cloud prompt tokens**).
- **Prefix-Affinity Request Queue Scheduler** (`--prefix-affinity-queue` / `CTXIR_PREFIX_AFFINITY_QUEUE=1`): coalesces concurrent local LLM requests sharing the same BLAKE3 `X-Ctxir-Affinity-Key` ahead of different-prefix waiters (with anti-starvation `max_streak=4`, `X-Ctxir-Queue-Reordered: true`, `prefix_queue_reordered_total`). Verified live on `lfm3:latest` interleaved multi-agent fleet (`A1, B1, A2, B2` -> `A1, A2, B1, B2`, cutting total prefill compute by **-32.3%** and Agent-Alpha completion time by **-38.5%**).
- **Opt-In `--inject-stream-usage` & Measured Upstream TTFT (`avg_ttft_ms`)**: injects `stream_options.include_usage=true` on streaming OpenAI requests when absent and tracks measured upstream Time-To-First-Token (`avg_ttft_ms` / `ctxir_proxy_avg_ttft_ms`).
- **Real Upstream Response Headers & Full `ctxir-pulse` FinOps Propagation + Alerting**: emits CORS-exposed `X-Ctxir-Upstream-Prompt-Tokens` / `X-Ctxir-Upstream-Cached-Tokens` (parsed in `@ctxir/sdk`), forwards full tenant/token/cost/real-usage OTLP attributes into `ctxir-pulse` SQLite + `/ui` `(real)` vs `(sim)` display, and triggers `--alert-min-hit-ratio` webhooks on degraded `real_upstream_hit_ratio`.

## [1.16.0] - 2026-12-24

Major Agent Harness, Ollama, `ctxir-mcp`, & Real Upstream Metrics Release — fixes real-world coding harness bugs (`dsh`, Cline, Aider, OpenCode, Goose, Roo, Codex CLI, Claude Code), adds live `ctxir-mcp` stdio/HTTP proxy & native Rust `ctxir-cli mcp`, adds `ctxir doctor`, HTTP/1.1 Keep-Alive, `--debug-requests`, and separates real upstream-reported KV-cache hits & reconciled USD savings from simulated estimates across all proxies, dashboards, SDKs, and VS Code/desktop UIs.

### Fixed
- **Lossless Multi-Turn Tool Calling & Multimodal Message Healing** (Rust `ctxir-proxy` & Python `ctxir proxy`): stopped destructively overwriting `messages` with text-only compiled turns. Non-leading-system turns now preserve `assistant.tool_calls`, `content: null`, `reasoning_content`, `thinking`, Ollama `images`, OpenAI multimodal `image_url` arrays, and Anthropic `tool_use`/`tool_result` blocks 100% verbatim while surgically healing leading system prompts and deduplicating/sorting `tools` (preserving `function.strict`).
- **Native Ollama `/api/chat` & `application/x-ndjson` Live Streaming**: added `/api/chat` (`ollama` protocol, never injecting OpenAI-only `prompt_cache_key`) and live line-by-line streaming for `application/x-ndjson` / `application/ndjson` across Rust and Python proxies.
- **Chunked Inbound POST Bodies & `Expect: 100-continue`**: added inbound `Transfer-Encoding: chunked` decoding in Python `CtxirProxyServer` (matching Rust `ctxir-proxy` for Go `net/http` / Rust `reqwest` / Node `undici` harnesses) and immediate `HTTP/1.1 100 Continue` handshakes in Rust `ctxir-proxy`.
- **`/openapi.json` Version Sync in Installed PyPI Wheels**: fixed `python/ctxir/openapi.py` wheel fallback (previously hardcoded `"1.6.0"`) to dynamically stamp live `ctxir.__version__` and include `/api/chat` and `/admin/*`; stamped live crate version in Rust `ctxir-proxy` and `telemetry.py`.
- **Space/Hyphen Volatile Marker Healing**: aligned Rust `ctxir-core` (`lint.rs`) and Python (`adapters.py`) to detect `Request ID:`, `request-id:`, `Session ID:`, `Trace ID:`, and `Current Time:`.
- **`ctxir-desk` UI Live Metrics & Inspector Contract**: fixed `apps/ctxir-desk/ui/app.js` metric field names (`avg_simulated_cache_hit_ratio`, `requests_total`, real upstream hit/cost) and `POST /ui/inspect` `"body"` payload key.

### Added
- **Real Upstream-Reported Cache-Hit & Reconciled FinOps USD Telemetry**: both Rust `ctxir-proxy` and Python `CtxirProxyServer` now extract real provider-reported usage from buffered JSON and live SSE/NDJSON streams (`usage.prompt_tokens_details.cached_tokens`, `prompt_cache_hit_tokens`, `cache_read_input_tokens`, `input_tokens_details.cached_tokens`, and Ollama `prompt_eval_count`), exposing `upstream_usage_responses`, `upstream_prompt_tokens_total`, `upstream_cached_tokens_total`, `real_upstream_cache_hit_ratio` (`null` when unreported), `real_upstream_cost_usd_today`, and `real_upstream_savings_usd_today` in `/metrics`, `/metrics/prometheus`, `/ui`, `ctxir-desk`, `ctxir-vscode`, and `@ctxir/sdk`.
- **`ctxir-mcp` Canonicalizer, Lockfile, Live Stdio/HTTP Proxy Bridge & Native Rust `ctxir-cli mcp`**: deterministic tool/JSON Schema canonicalization, `ctxir-mcp.lock.json` drift detection (`ctxir mcp pin|check`), and transparent live `ctxir mcp proxy` stdio/HTTP JSON-RPC 2.0 bridges with strict lock blocking (`-32001`).
- **`ctxir doctor` Preflight CLI & Sanitized `--debug-requests`**: 1-command diagnostics for IPv4/IPv6 `localhost`, Ollama/vLLM model catalogs, proxy auto-healing, and harness env vars; metadata-only `--debug-requests` (`CTXIR_DEBUG_REQUESTS=1`) stderr logging with zero PII/secret leakage.
- **RFC 9112 HTTP/1.1 Keep-Alive Reuse** in native Rust `ctxir-proxy` (up to 128 requests/socket, 5s idle timeout).
- **`ctxir-gate` v2** (multi-suite `ctxir-gate.json`, directory auto-discovery, custom per-model USD pricing, JUnit XML) & SQLite WAL hardening in `ctxir-pulse`.
- **Live Ollama Harness Verifier** (`examples/verify_ollama_harness.py`) and cross-language Rust-vs-Python parity, SSE/failover, fuzz/chaos, and 5-harness matrix suites.

## [1.15.1] - 2026-12-24

Public Registry Publishing Release: first live multi-registry publish to **PyPI (`ctxir`)**, **npm (`@ctxir/sdk`)**, and **crates.io (`ctxir-core`, `ctxir-cli`, `ctxir-proxy`)**, plus GitHub Pages landing site (`https://arm00pv.github.io/ctxir/`), strict TypeScript 5.8 build fixes (`rewriteRelativeImportExtensions` & `tenant` forwarding in `PrefixFlow`), and GitHub Environment support (`pypi`, `npm`, `crates`) in `.github/workflows/release.yml`.

## [1.15.0] - 2026-12-24

Launch-Ready Full-Stack Platform Release: `ctxir-pulse` Prometheus exposition, rolling time-window FinOps queries, and outbound Slack/PagerDuty alert routing; `ctxir-mesh` distributed region-aware KV-affinity router & KEDA/HPA GPU autoscaling advisor; 1-command full-stack showcase; and enterprise community trust documentation (`SECURITY.md`, `CONTRIBUTING.md`, GitHub issue templates).

### Added
- **Phase 40 — `ctxir-pulse` Production Upgrades & `ctxir-mesh` Layer 3 Fleet Router**:
  - Added `GET /metrics/prometheus`, rolling `GET /api/summary?since_hours=`, and non-blocking outbound alert webhooks (`--alert-webhook-url`, `--alert-min-hit-ratio`) to `ctxir-pulse`.
  - Added Layer 3 `ctxir-mesh` (`MeshClusterRouter`, `MeshNode`, `MeshRouteDecision`, `MeshScalingAdvice`) for region-preferring, load-shedding BLAKE3 HRW KV-affinity routing, hot-prefix TTL tracking, KEDA/HPA scaling advice (`evaluate_scaling()`), and Prometheus metrics.
- **Phase 41 — Public Launch & Community Readiness**:
  - Added 1-command offline full-stack showcase (`examples/phase41_full_stack_showcase.py`) verifying `ctxir-gate`, `ctxir-flow`, `ctxir-proxy` ⇄ `ctxir-pulse`, and `ctxir-mesh` end-to-end in ~2 seconds.
  - Added `SECURITY.md`, `CONTRIBUTING.md`, `.github/ISSUE_TEMPLATE/` forms, and README badges + live benchmark summary table.

## [1.14.0] - 2026-12-24

Full Multi-Product Platform Release: parallel DAG & async `ctxir-flow` in Python & TypeScript (`@ctxir/sdk`), `ctxir-desk` desktop workbench scaffold (Tauri v2 + Flatpak), `ctxir-pulse` Layer 3 SQLite FinOps collector & centralized policy control plane, live Homebrew Tap & Scoop Bucket distribution, and automated tap publishing on `v*` tags.

### Added
- **Phase 37 — Parallel DAG & Async `ctxir-flow` + OS Package Manager Manifests**:
  - Added `FlowParallelGroup` (`flow.add_parallel(...)`) for concurrent thread-pool / `asyncio.gather` specialist fan-out with strict declared-order deterministic merging, plus `PrefixFlow.run_async(...)`.
  - Added `scripts/generate_manifests.py` and `packaging/` manifests for Homebrew (`ctxir.rb`), Scoop (`ctxir.json`), Winget (`arm00pv.ctxir.yaml`), Arch AUR (`PKGBUILD`), and Flatpak AppStream (`ctxir-desk`).
- **Phase 38 — Live Companion Repos, TypeScript `PrefixFlow` & `ctxir-desk` Scaffold**:
  - Published live `arm00pv/homebrew-tap`, `arm00pv/scoop-bucket`, and private `arm00pv/ctxir-internal`.
  - Added zero-dependency `PrefixFlow` & `FlowParallelGroup` to `@ctxir/sdk` (`sdks/ts/src/flow.ts`).
  - Scaffolded Layer 2 Product #3 `ctxir-desk` (`apps/ctxir-desk/`: Tauri v2 bundle config, zero-build in-memory-auth UI shell, and Flatpak builder manifest).
- **Phase 39 — `ctxir-pulse` Layer 3 Control Plane MVP & Automated Tap Publishing**:
  - Added zero-dependency SQLite-backed `ctxir-pulse` server (`python/ctxir/pulse.py`, `ctxir pulse` CLI, `CtxirPulseServer`, `PulseConfig`, `PulseStore`) ingesting OTLP traces (`/ingest/otlp`, `/v1/traces`), HMAC-SHA256 verified webhooks (`/ingest/webhook`), and metadata-only audit JSONL (`/ingest/audit`), serving `/api/summary`, `/api/alerts`, centralized `POST /api/policies/push` live reload, and built-in `/ui`.
  - Added opt-in `publish_taps` CI release job (`ENABLE_TAP_PUBLISH=true`, `TAP_GITHUB_TOKEN`) to `.github/workflows/release.yml`.

## [1.13.0] - 2026-12-24

Developer Product Suite Launch: VS Code / Cursor extension (`ctxir-vscode`), Layer 2 PR regression gate (`ctxir-gate` CLI + reusable GitHub Action), Layer 2 prefix-native multi-agent orchestrator (`ctxir-flow`), Apache-2.0 licenses, `SHA256SUMS.txt` release manifests, and pre-wired multi-registry publishing automation (PyPI, npm, crates.io, VS Code Marketplace, Open VSX).

### Added
- **Phase 34 — VS Code / Cursor Extension (`extensions/vscode`, `ctxir-vscode`) & Multi-Registry Distribution**:
  - Zero-runtime-dependency extension (`9.99 KB` `.vsix`) with live KV-cache status bar gauge, Telemetry & FinOps + Tenant Governance sidebar views, OS Keychain (`context.secrets`) API key storage, one-click selection/file `POST /ui/inspect` auto-heal Markdown report, policy hot-reload, and local proxy launcher.
  - Added root and package Apache-2.0 `LICENSE` files, `crates.io` dependency version pins, `docs/PUBLISHING.md`, `SHA256SUMS.txt` generation, and opt-in `ENABLE_*_PUBLISH` CI release jobs in `.github/workflows/release.yml`.
- **Phase 35 — `ctxir-gate` (KV-Cache & FinOps PR Regression Gate)**:
  - Added `ctxir.gate` (`load_gate_frames`, `evaluate_gate`, `GateThresholds`, `GateReport`), `ctxir gate` CLI subcommand (`--baseline`, `--min-hit-ratio`, `--max-cost-increase-pct`, `--max-lint-errors`, `--compare-healed`, `--markdown-out`), and reusable composite GitHub Action `actions/ctxir-gate/action.yml` posting PR comments and `$GITHUB_STEP_SUMMARY` reports.
  - Added trademark-safe product ecosystem blueprint & viability study (`docs/ECOSYSTEM_ARCHITECTURE.md`) and gitignored `/internal/` for private founder playbooks.
- **Phase 36 — `ctxir-flow` (Prefix-Native Multi-Agent Workflow Orchestrator)**:
  - Added `ctxir.flow` (`PrefixFlow`, `FlowAgent`, `FlowState`, `FlowStepRecord`, `FlowRunResult`) orchestrating sequential, conditionally branching, and tool-using specialist agents over a shared immutable root `ContextFrame` via `slice_for_subagent`, preserving 100% of the root prefix across handoffs, enforcing `max_steps` / `max_cost_usd`, and composing directly with `evaluate_gate(result.frames)`.

## [1.12.0] - 2026-12-23

Multi-model FinOps accuracy & compliance auditing: per-model custom USD pricing overrides (`model_pricing` in `--policy-file`, hot-reloadable) and sanitized JSONL governance audit logging (`--audit-log` / `CTXIR_AUDIT_LOG`) across Rust `ctxir-proxy`, Python `ctxir proxy`, Helm chart, OpenAPI 3.1, and `@ctxir/sdk`.

### Added
- **Phase 33 — Per-Model Custom Pricing Overrides & Sanitized JSONL Audit Logging**:
  - Added optional `model_pricing` map in `--policy-file` (`ModelPricingOverride` with `input_per_million_usd`, optional `cached_input_per_million_usd`, optional `cache_write_per_million_usd`, supporting exact names & longest trailing-`*` prefix wildcards) across Rust `ctxir-proxy` and Python `ctxir proxy`, live hot-reloadable via `POST /admin/policy/reload` and exposed in `GET /admin/policy`.
  - Added optional sanitized JSONL compliance audit log (`--audit-log` / `CTXIR_AUDIT_LOG`) recording every governance decision (`allowed`, `policy_denied`, `quota_exceeded`, `budget_exceeded`, `rate_limited`, `unauthorized`, `policy_reloaded`) with tenant, model, token, cost/savings, and HTTP status metadata — strictly excluding prompt text, response bodies, and credentials.
  - Exposed `audit_log_enabled` in `GET /health`, `audit_events_written` / `ctxir_proxy_audit_events_written_total` in `/metrics` & Prometheus, wired `proxy.auditLog` into `charts/ctxir-proxy` (compatible with `readOnlyRootFilesystem: true`), updated OpenAPI 3.1.0, and added `ModelPricingOverride` to `@ctxir/sdk`.

## [1.11.0] - 2026-12-23

Hard FinOps spend guardrails: configurable provider pricing profiles (`--pricing-profile vllm|openai|anthropic` / `CTXIR_PRICING_PROFILE`) and atomic per-tenant rolling UTC-day USD spend caps (`daily_budget_usd` in `--policy-file` and `--tenant-daily-budget-usd` / `CTXIR_TENANT_DAILY_BUDGET_USD`) across Rust `ctxir-proxy`, Python `ctxir proxy`, Helm chart, OpenAPI 3.1, and `@ctxir/sdk`.

### Added
- **Phase 32 — Pricing Profiles & Hard Per-Tenant Daily USD Spend Caps**:
  - Added `--pricing-profile vllm|openai|anthropic` (`CTXIR_PRICING_PROFILE`, `resolve_pricing_profile`) across Rust `ctxir-proxy`, Python `ctxir proxy`, and Helm (`proxy.pricingProfile`) to calibrate prefix-cache cost & savings against self-hosted vLLM, OpenAI, or Anthropic pricing curves.
  - Added atomic pre-upstream per-tenant rolling UTC-day USD budget enforcement (`daily_budget_usd` in `--policy-file` tiers + global `--tenant-daily-budget-usd` / `CTXIR_TENANT_DAILY_BUDGET_USD`), returning `X-Ctxir-Tenant-Budget-Used-Usd` / `-Remaining-Usd` / `-Limit-Usd` headers on allowed calls and HTTP `429 Too Many Requests` + `"budget_exceeded"` signed webhooks + `ctxir_proxy_budget_exceeded_requests_total` on cap breach without mutating token/cost counters on rejected calls.
  - Exposed `daily_budget_usd_limit`, `budget_remaining_usd_today`, and `budget_utilization_ratio` in `GET /admin/tenants`, documented all fields/headers in OpenAPI 3.1.0, and added `meta.tenantBudget` + `CtxirHttpError.isBudgetExceeded` to `@ctxir/sdk`.

## [1.10.0] - 2026-12-23

FinOps showback & chargeback attribution: real-time per-tenant USD cost and KV-cache prefix savings tracking (`X-Ctxir-Est-Cost-Usd`, `X-Ctxir-Est-Savings-Usd`, `GET /admin/tenants`, `GET /metrics`, Prometheus gauges, v2 persistent `--state-file` snapshots, `/ui` Governance Panel, OpenAPI 3.1, and `@ctxir/sdk`).

### Added
- **Phase 31 — Per-Tenant Dollar Cost & KV-Cache Savings Attribution**:
  - Surfaced per-request `estimated_cost_usd` & `estimated_savings_usd` directly from `ctxir-core`'s `PrefixCacheSimulator` (`PricingModel`) in Rust `HealOutcome` and Python `MiddlewareAudit`, emitted on every healed response via `X-Ctxir-Est-Cost-Usd` and `X-Ctxir-Est-Savings-Usd` (exposed through CORS).
  - Tracked rolling UTC-day per-tenant spend and KV-cache savings in both Rust `ctxir-proxy` and Python `ctxir proxy`, persisted atomically in `--state-file` v2 snapshots (backwards-compatible with v1 state files), and exposed in `GET /admin/tenants` (`estimated_cost_usd_today`, `estimated_savings_usd_today`, `total_estimated_cost_usd_today`, `total_estimated_savings_usd_today`), `GET /metrics`, and Prometheus (`ctxir_proxy_total_cost_usd_today`, `ctxir_proxy_total_savings_usd_today`, `ctxir_proxy_tenant_cost_usd_today{tenant="..."}`, `ctxir_proxy_tenant_savings_usd_today{tenant="..."}`).
  - Added live **Est. Cost / Saved ($)** column and fleet totals to the built-in `/ui` Web Dashboard Governance Panel, updated OpenAPI 3.1.0, and parsed `meta.estimatedCostUsd` / `meta.estimatedSavingsUsd` in `@ctxir/sdk`.

## [1.9.0] - 2026-12-23

Governance introspection & live control-plane UI: authenticated `GET /admin/policy` and `GET /admin/tenants` endpoints across Rust `ctxir-proxy` and Python `ctxir proxy`, live Tenant Governance & One-Click Policy Reload panel in the built-in `/ui` Web Dashboard, OpenAPI 3.1.0 schemas, and typed `client.getPolicy()` / `client.getTenants()` methods in `@ctxir/sdk`.

### Added
- **Phase 30 — Admin Governance APIs (`GET /admin/policy`, `GET /admin/tenants`) & Web UI Governance Panel**:
  - Added authenticated `GET /admin/policy` (returning sanitized active `default` + `tenants` tiers, global defaults, and reload counters with zero secret leakage) and `GET /admin/tenants` (merging configured policy tenants and active metered tenants with `tokens_used_today`, `daily_tokens_limit`, `tokens_remaining_today`, `quota_utilization_ratio`, `rpm_limit`, `burst_limit`, and `allowed_models`) across Rust `ctxir-proxy` and Python `ctxir proxy`.
  - Upgraded the built-in `/ui` Web Dashboard (`crates/ctxir-proxy/src/dashboard.html` & `python/ctxir/ui.py`) with a live **Tenant Governance & Live Policy Control** panel supporting in-memory `X-Ctxir-Api-Key` entry, real-time tenant quota utilization bars, and one-click `POST /admin/policy/reload`.
  - Documented `GET /admin/policy` and `GET /admin/tenants` in OpenAPI 3.1.0 and added `client.getPolicy()` / `client.getTenants()` with TypeScript types to `@ctxir/sdk`.

## [1.8.0] - 2026-12-23

Zero-downtime SaaS operations: live policy hot-reload (authenticated `POST /admin/policy/reload` + background `--policy-watch-interval` / `CTXIR_POLICY_WATCH_INTERVAL_S`) and crash-safe persistent rolling UTC-day tenant quota snapshots (`--state-file` / `CTXIR_STATE_FILE`) across Rust `ctxir-proxy`, Python `ctxir proxy`, Helm chart, OpenAPI 3.1 contract, and `@ctxir/sdk`.

### Added
- **Phase 29 — Live Policy Hot-Reload & Persistent Tenant Quota State**:
  - Added authenticated `POST /admin/policy/reload` endpoint and optional background file-change watcher (`--policy-watch-interval` / `CTXIR_POLICY_WATCH_INTERVAL_S`) across Rust `ctxir-proxy` and Python `ctxir proxy`. Validates incoming JSON atomically (keeping the previous active policy intact and returning HTTP `422` on malformed edits), emits signed `"policy_reloaded"` webhooks, and tracks `ctxir_proxy_policy_reloads_total` / `ctxir_proxy_policy_reload_errors_total` in Prometheus.
  - Added optional atomic disk-backed rolling UTC-day tenant quota snapshots (`--state-file` / `CTXIR_STATE_FILE`) using temp-file + rename replacement so intraday tenant token usage survives pod restarts and rolling updates while automatically resetting at UTC midnight.
  - Exposed `policy_watch_enabled` & `state_file_enabled` in `GET /health`, added `proxy.policyWatchIntervalSeconds` & `proxy.statePersistence` (`existingClaim` PVC or `emptyDir`, compatible with `readOnlyRootFilesystem: true`) in `charts/ctxir-proxy`, documented `POST /admin/policy/reload` in OpenAPI 3.1, and added `client.reloadPolicy()` to `@ctxir/sdk`.

## [1.7.0] - 2026-12-23

Multi-tenant product governance & billing/alerting integration: per-tenant JSON policy tiers (`--policy-file` / `CTXIR_POLICY_FILE`) with per-tenant RPM, burst, daily token quotas, and model allowlists (HTTP `403 Forbidden`), plus non-blocking HMAC-SHA256 signed event webhooks (`--webhook-url` / `CTXIR_WEBHOOK_URL`, `--webhook-secret` / `CTXIR_WEBHOOK_SECRET`) across Rust `ctxir-proxy`, Python `ctxir proxy`, Helm chart, OpenAPI 3.1 contract, and `@ctxir/sdk`.

### Added
- **Phase 28 — Per-Tenant Policy Tiers & HMAC-SHA256 Signed Event Webhooks**:
  - Added JSON-backed per-tenant policy tiers (`PolicyConfig`, `TenantPolicy`, `ResolvedTenantPolicy`, `--policy-file` / `CTXIR_POLICY_FILE`) supporting `default` + `tenants` overrides for `rpm`, `burst`, `daily_tokens`, and `allowed_models` (exact match or trailing `*` prefix wildcard, with empty `[]` overriding default to unrestricted). Disallowed models return HTTP `403 Forbidden` with structured JSON details and `ctxir_proxy_policy_denied_requests_total`.
  - Added bounded non-blocking background governance webhooks (`--webhook-url` / `CTXIR_WEBHOOK_URL`, `--webhook-secret` / `CTXIR_WEBHOOK_SECRET`) emitting `quota_exceeded`, `rate_limited`, `policy_denied`, and `replica_failover` JSON events with `X-Ctxir-Event` and pure-Rust FIPS 180-4 / RFC 2104 `X-Ctxir-Signature-256: sha256=<hex>` headers (zero new Rust crates, verified against RFC 4231 test vectors).
  - Exposed `policy_loaded` & `webhook_enabled` in `GET /health`, `policy_denied_requests` / `webhooks_delivered` / `webhook_errors` in `GET /metrics` & Prometheus, ConfigMap + Secret wiring (`proxy.policyConfigMap`, `proxy.webhookUrl`, `proxy.webhookSecret`) in `charts/ctxir-proxy`, and WebCrypto `verifyWebhookSignature()` + `CtxirHttpError.isPolicyDenied` in `@ctxir/sdk`.

## [1.6.0] - 2026-12-23

Extension & product integration layer: machine-readable OpenAPI 3.1.0 contract (`GET /openapi.json` + `docs/openapi.json`), optional browser/IDE extension CORS (`--cors-origin` / `CTXIR_CORS_ORIGIN`), and the zero-dependency TypeScript/JavaScript SDK (`sdks/ts/` -> `@ctxir/sdk`).

### Added
- **Phase 27 — OpenAPI 3.1 Contract, Extension CORS & Zero-Dependency TypeScript SDK (`@ctxir/sdk`)**:
  - Added full OpenAPI 3.1.0 specification (`crates/ctxir-proxy/src/openapi.json` & `docs/openapi.json`) served natively at `GET /openapi.json` by both Rust `ctxir-proxy` and Python `ctxir proxy` and linked from the `/ui` Web Dashboard header.
  - Added optional `--cors-origin <origin>` / `CTXIR_CORS_ORIGIN` (`OPTIONS` 204 preflight + `Access-Control-Allow-Origin` / `Access-Control-Expose-Headers` exposing all `X-Ctxir-*` and `X-RateLimit-*` headers) across Rust, Python, and `charts/ctxir-proxy` so web apps and Chrome/VS Code extensions can integrate directly.
  - Added zero-dependency TypeScript/JavaScript SDK at `sdks/ts/` (`@ctxir/sdk`) providing `CtxirClient`, `CtxirHttpError`, `extractCtxirMeta`, incremental SSE `streamChatCompletions`, and drop-in `createSdkFetch()` adapter for official OpenAI & Anthropic JS SDKs — verified end-to-end on Node 24 in CI.

## [1.5.0] - 2026-12-23

Multi-tenant SaaS & extension platform gateway controls: constant-time inbound proxy authentication (`--proxy-api-key` / `CTXIR_PROXY_API_KEY`) and per-tenant rolling UTC-day input token quotas (`--tenant-daily-tokens` / `CTXIR_TENANT_DAILY_TOKENS`) across Rust `ctxir-proxy`, Python `ctxir proxy`, and the Kubernetes Helm chart.

### Added
- **Phase 26 — Constant-Time Inbound Proxy Auth & Per-Tenant Daily Token Quotas**:
  - Added constant-time inbound proxy authentication (`--proxy-api-key` / `CTXIR_PROXY_API_KEY`) protecting `/v1/*` and `/ui/inspect` while keeping `/health` open for Kubernetes probes. Supports dual-header `X-Ctxir-Api-Key` (stripped before upstream forwarding so upstream provider `Authorization: Bearer sk-...` passes through untouched) as well as `Authorization: Bearer <proxy-key>` fallback, returning HTTP `401 Unauthorized` + `WWW-Authenticate` on failure.
  - Added pre-upstream per-tenant rolling UTC-day input token quota enforcement (`--tenant-daily-tokens` / `CTXIR_TENANT_DAILY_TOKENS`) metered from `ctxir-core`'s calibrated `ContextFrame.total_tokens()`, returning `X-Ctxir-Tenant-Tokens-Used` / `-Remaining` / `-Limit` headers on allowed calls and HTTP `429 Too Many Requests` + `Retry-After` (seconds until UTC midnight) on overflow.
  - Exposed `proxy_auth_enabled` & `tenant_daily_tokens` in `GET /health`, `tenant_tokens_today` in `GET /metrics`, Prometheus metrics (`ctxir_proxy_unauthorized_requests_total`, `ctxir_proxy_quota_exceeded_requests_total`, `ctxir_proxy_tenant_tokens_today{tenant="..."}`), and secret-backed `proxy.proxyApiKeySecret` + `proxy.tenantDailyTokens` in `charts/ctxir-proxy`.

## [1.4.0] - 2026-12-23

SaaS OpenTelemetry OTLP auth headers (`--otlp-headers` / `CTXIR_OTLP_HEADERS`) and per-tenant token-bucket rate limiting (`--rate-limit-rpm` / `--rate-limit-burst`) across both Rust `ctxir-proxy`, Python `ctxir proxy`, and the Kubernetes Helm chart.

### Added
- **Phase 25 — SaaS OTLP Auth Headers & Per-Tenant Token-Bucket Rate Limiting**:
  - Added standard OTEL `Key=Value` header parsing (`parse_otlp_headers`) and `--otlp-headers` / `CTXIR_OTLP_HEADERS` support (e.g. `Authorization=Bearer ...`, `X-Honeycomb-Team=...`) across Rust `ctxir-proxy` and Python `ctxir proxy`, strictly keeping credentials out of `/health`, `/metrics`, logs, and spans.
  - Added bounded per-tenant continuous token-bucket rate limiting (`--rate-limit-rpm` / `CTXIR_RATE_LIMIT_RPM`, `--rate-limit-burst` / `CTXIR_RATE_LIMIT_BURST`) on LLM API routes keyed by `X-Ctxir-Tenant`, `X-Tenant-Id`, or hashed API key — returning `X-RateLimit-Limit` / `X-RateLimit-Remaining` on allowed requests and HTTP `429 Too Many Requests` + `Retry-After` on overflow while never blocking `/health`, `/metrics`, or `/ui`.
  - Exposed `ctxir_proxy_rate_limited_requests_total` in Prometheus metrics, `rate_limit_rpm` in `GET /health`, and secret-backed `proxy.otlpHeadersSecret` + `proxy.rateLimitRpm` / `proxy.rateLimitBurst` in `charts/ctxir-proxy`.

## [1.3.0] - 2026-12-23

Native non-blocking OpenTelemetry OTLP/JSON span push (`--otlp-endpoint` / `CTXIR_OTLP_ENDPOINT`) in both Rust `ctxir-proxy` and Python `ctxir proxy`, plus automated OCI Helm chart publishing to `oci://ghcr.io/arm00pv/charts/ctxir-proxy`.

### Added
- **Phase 24 — Native Proxy OTLP/JSON Span Exporter & OCI Helm Chart Publishing**:
  - Added bounded non-blocking background OpenTelemetry OTLP/JSON trace export (`--otlp-endpoint` / `CTXIR_OTLP_ENDPOINT`, `--otlp-service-name` / `CTXIR_OTLP_SERVICE_NAME`) to both native Rust `ctxir-proxy` (zero new crates, reuses `UpstreamStream` HTTP/HTTPS/`--ca-cert` transport) and Python `ctxir proxy`.
  - Emits sanitized `resourceSpans` with GenAI & `ctxir` KV-cache attributes (`gen_ai.system`, `gen_ai.request.model`, `ctxir.auto_healed`, `ctxir.stable_prefix_hash`, `ctxir.affinity_key`, `ctxir.target_replica`, `ctxir.sim_cache_hit_ratio`) without leaking prompt content or secrets, and exposes `otlp_enabled` in `GET /health` plus `ctxir_proxy_otlp_spans_exported_total` / `ctxir_proxy_otlp_export_errors_total` in Prometheus metrics.
  - Added `proxy.otlpEndpoint` / `proxy.otlpServiceName` to `charts/ctxir-proxy` and added automated `publish_helm_oci` job to `.github/workflows/publish-ghcr.yml` pushing `oci://ghcr.io/arm00pv/charts/ctxir-proxy:<version>` on every `v*` release tag.

## [1.2.0] - 2026-12-22

Enterprise custom PEM CA certificate bundle support (`--ca-cert` / `CTXIR_CA_CERT`) across both native Rust `ctxir-proxy` and Python `ctxir proxy`, plus a production-hardened Kubernetes Helm v3 chart (`charts/ctxir-proxy/`).

### Added
- **Phase 23 — Enterprise Custom CA Bundles (`--ca-cert` / `CTXIR_CA_CERT`) & Kubernetes Helm Chart**:
  - Added zero-crate-bloat pure-Rust PEM certificate parser (`parse_pem_certificates`) and `--ca-cert <pem-path>` / `CTXIR_CA_CERT` support to `crates/ctxir-proxy`, extending `webpki-roots` with custom internal-PKI root CAs for enterprise LLM gateways.
  - Added matching `--ca-cert <pem-path>` / `CTXIR_CA_CERT` `ssl.SSLContext` support (with fail-fast validation and HTTPS health-probe propagation) to Python `ctxir proxy`, and exposed `"custom_ca_loaded": true|false` in `GET /health` across both engines.
  - Added production-hardened Kubernetes Helm v3 chart at `charts/ctxir-proxy/` supporting single upstream, multi-replica HRW `--upstreams` pools, active health probing, enterprise `customCa.existingSecret` / `existingConfigMap` mounts, optional Prometheus `ServiceMonitor`, `PodDisruptionBudget`, and sidecar-discoverable Grafana dashboard ConfigMap — automatically validated via `helm lint` + `helm template` in CI.

## [1.1.0] - 2026-12-22

Native `rustls` HTTPS upstream support and full HTTP/1.1 `Transfer-Encoding: chunked` JSON & SSE response decoding in the standalone Rust `ctxir-proxy` binary, plus automated live GHCR container image publishing (`ghcr.io/arm00pv/ctxir`).

### Added
- **Phase 22 — Native Rustls HTTPS Upstreams, Chunked Response Decoding & Live GHCR Publishing**:
  - Added pure-Rust `rustls` + `webpki-roots` TLS 1.2/1.3 client support (gated behind default-enabled `tls` Cargo feature; `--no-default-features` keeps zero TLS crates for local-only HTTP builds) to `crates/ctxir-proxy`, allowing the standalone native Rust `ctxir-proxy` binary to forward directly to cloud HTTPS endpoints (`https://api.openai.com`, `https://api.anthropic.com`, `https://api.deepseek.com`, `https://openrouter.ai/api`) with SNI, HTTP/1.1 ALPN, and active HTTPS background health probing.
  - Added full HTTP/1.1 `Transfer-Encoding: chunked` upstream response decoding in `ctxir-proxy` for both buffered JSON responses (`read_chunked_body_to_vec`) and incremental streaming SSE responses (`stream_chunked_sse`), plus `Accept-Encoding: identity` normalization.
  - Exposed `"tls_enabled": true|false` in `GET /health` across both Rust and Python proxies and surfaced `+ TLS` in the `/ui` Web Dashboard header badge.
  - Enabled automated GitHub Container Registry publishing (`ENABLE_GHCR_PUBLISH=true` -> `ghcr.io/arm00pv/ctxir:1.1.0` & `:latest`) and updated `deploy/docker-compose.yml` and `deploy/k8s-sidecar.yaml`.

## [1.0.0] - 2026-12-22

Stable **1.0.0** production release of `ctxir` — Prefix-Cache-Safe Context IR, Multi-Provider Compiler, Zero-Dependency Rust BPE Tokenizer, Drop-In SDK Middleware, Native Rust & Python HTTP Proxies with Built-In `/ui` Dashboard, and Multi-Replica BLAKE3 Rendezvous (HRW) Affinity Routing with Active Background Health Probing.

### Added
- **Phase 21 — Active Background Replica Health Probing & `v1.0.0` Stable Release**:
  - Added optional active background health prober (`--health-interval <secs>` / `CTXIR_HEALTH_INTERVAL_S`, `--health-path <path>` / `CTXIR_HEALTH_PATH`) to both Python `ctxir proxy` and native Rust `ctxir-proxy`.
  - Unhealthy replicas (HTTP `>= 500` or unreachable TCP) are proactively demoted behind healthy replicas in BLAKE3 HRW order—eliminating connection-refused latency spikes—and automatically restored to their primary HRW slot upon recovery.
  - Surfaced live per-replica health status across `GET /health` (`replica_health`), `GET /metrics`, `GET /metrics/prometheus` (`ctxir_proxy_replica_healthy{replica="..."} 0|1`), the built-in `/ui` Web Dashboard (live green/red replica dots), and `deploy/grafana-dashboard.json`.
  - Promoted package classifier to `Development Status :: 5 - Production/Stable`.

## [0.9.0] - 2026-12-22

Multi-replica BLAKE3 Rendezvous (HRW) KV-cache affinity routing, automatic ordered failover, `llm-d`/vLLM affinity headers, and PyPI/`crates.io` package metadata polish.

### Added
- **Phase 20 — Multi-Replica Rendezvous (HRW) KV-Cache Affinity Router & Failover**:
  - Added `rank_replicas_hrw(affinity_key, replicas)` in `ctxir-core` (using BLAKE3 Highest Random Weight hashing) and exposed it to Python (`ctxir.rank_replicas_hrw`) so Rust and Python produce bit-identical replica routing order with minimal `1/N` churn on cluster scaling.
  - Added multi-replica `--upstreams <url1,url2,...>` / `CTXIR_UPSTREAMS` support with automatic ordered failover across unreachable replicas to both Python `ctxir proxy` and native Rust `ctxir-proxy`.
  - Computes stable shared-prefix affinity keys (`PinnedPrefix + ToolSet + MemorySlice`), keeping multi-turn conversations and forked sub-agents pinned to the exact same GPU replica while forwarding `X-Ctxir-Affinity-Key` / `X-Ctxir-Stable-Prefix-Hash` upstream (for `llm-d` / vLLM / SGLang Router) and returning `X-Ctxir-Target-Replica`.
  - Added per-replica Prometheus counters (`ctxir_proxy_requests_by_replica_total`, `ctxir_proxy_failover_events_total`), replica traffic bars in the built-in `/ui` Web Dashboard, and Panel 7 in `deploy/grafana-dashboard.json`.
  - Added `homepage`, `keywords`, `categories` in `Cargo.toml` and `[project.urls]` in `pyproject.toml` for `crates.io` / PyPI publishing readiness.

## [0.8.0] - 2026-12-22

Built-in zero-dependency Web UI (`/ui`) and interactive Prefix-Heal Playground (`/ui/inspect`) across both Python `ctxir proxy` and native Rust `ctxir-proxy`, plus verified public anonymous installation & self-update.

### Added
- **Phase 19 — Built-In Zero-Dependency Web UI (`/ui`) & Playground (`/ui/inspect`)**:
  - Added self-contained HTML/SVG/JS live observability dashboard served at `GET /` and `GET /ui` by both `ctxir proxy` (Python) and `ctxir-proxy` (native Rust `include_str!`), with strict `Content-Security-Policy`, `X-Frame-Options: DENY`, and `X-Content-Type-Options: nosniff`.
  - Features a live KV-cache hit-ratio gauge, KPI counters, per-protocol traffic bars, sanitized recent auto-healed request feed (`recent_events`, bounded to 25 entries, zero prompt/secret leakage), one-click GitHub Release update check, and an interactive `POST /ui/inspect` Prefix-Heal Playground supporting OpenAI Chat, OpenAI Responses, and Anthropic Messages.

## [0.7.0] - 2026-12-22

Standalone native Rust `ctxir-proxy` binary (zero external HTTP dependencies), built-in `ctxir update` CLI self-updater, one-command install/update scripts, and precompiled Linux/Windows CLI + proxy release binaries.

### Added
- **Phase 18 — Native Rust `ctxir-proxy` Binary & One-Command CLI Self-Updater**:
  - Added `crates/ctxir-proxy` — a zero-dependency standalone Rust HTTP reverse-proxy sidecar built purely on `std::net` + `ctxir-core` + `serde_json` (~5 MB RAM, zero external HTTP crates, zero new `Cargo.lock` entries). Auto-heals `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`, streams SSE incrementally, and serves `/health`, `/metrics`, and `/metrics/prometheus`.
  - Added `ctxir update` CLI command (`ctxir.updater`: `check_for_update`, `perform_update`, `select_wheel_asset`) supporting `--check`, `--version`, `--dry-run`, and authenticated private or public GitHub Releases.
  - Added one-command install/update scripts [scripts/install.sh](scripts/install.sh) (Linux/macOS) and [scripts/install.ps1](scripts/install.ps1) (Windows PowerShell).
  - Extended `.github/workflows/release.yml` to build and attach standalone `ctxir` + `ctxir-proxy` native binary archives (`ctxir-bins-linux-x86_64.tar.gz`, `ctxir-bins-windows-x86_64.zip`) alongside `cp310-abi3` wheels and sdist on every release.

## [0.6.0] - 2026-12-22

Deployment & distribution readiness release: pre-built Grafana dashboard, hardened Kubernetes sidecar manifests, and opt-in PyPI / GHCR publishing workflows.

### Added
- **Phase 17 — Grafana Dashboard, Kubernetes Sidecar & Opt-In PyPI/GHCR Publishing**:
  - Added ready-to-import Grafana dashboard ([deploy/grafana-dashboard.json](deploy/grafana-dashboard.json)) wired directly to every `ctxir_proxy_*` Prometheus metric (hit ratio gauge, auto-healed request counters, volatile lines extracted, protocol breakdown, and unique stable prefixes).
  - Added hardened Kubernetes sidecar manifest ([deploy/k8s-sidecar.yaml](deploy/k8s-sidecar.yaml)) with non-root UID `10001`, `readOnlyRootFilesystem: true`, dropped capabilities, `/health` liveness/readiness probes, and Prometheus scrape annotations.
  - Added opt-in OIDC PyPI Trusted Publisher job (`vars.ENABLE_PYPI_PUBLISH == 'true'`) in `.github/workflows/release.yml` and opt-in GHCR container build/push workflow (`.github/workflows/publish-ghcr.yml`, gated by `workflow_dispatch` or `vars.ENABLE_GHCR_PUBLISH == 'true'`).

## [0.5.0] - 2026-12-22

Production observability & sidecar packaging release: Prometheus `/metrics/prometheus` exposition, automated `cargo audit` CI security gate, and hardened multi-stage `Dockerfile` + Compose stack.

### Added
- **Phase 16 — Prometheus Exposition, Sidecar Packaging & Automated Security CI**:
  - Added Prometheus 0.0.4 text exposition endpoint (`GET /metrics/prometheus`) and `ProxyMetrics.to_prometheus()` with per-protocol labeled counters (`ctxir_proxy_requests_by_protocol_total{protocol="openai|openai_responses|anthropic"}`), healed-request counters, extracted volatile-line counters, and rolling simulated KV-cache hit-ratio gauge.
  - Added container-friendly `ProxyConfig.from_env()` reading `CTXIR_HOST`, `CTXIR_PORT`, `CTXIR_UPSTREAM`, `CTXIR_ANTHROPIC_TTL`, `CTXIR_STRICT_LINT`, and `CTXIR_TRACE_JSONL` in `ctxir proxy`.
  - Added multi-stage non-root `Dockerfile`, `.dockerignore`, and `deploy/docker-compose.yml` with built-in `/health` `HEALTHCHECK` and Prometheus scrape labels.
  - Added automated `security_audit` job to `.github/workflows/ci.yml` running `cargo audit --deny warnings` (RUSTSEC database check) and verifying zero third-party Python runtime dependencies on every push and PR.

## [0.4.0] - 2026-12-22

Language-agnostic local HTTP reverse-proxy sidecar (`ctxir proxy`), CLI exact BPE `--tiktoken` support, and hardened security-audited dependency floors.

### Added
- **Phase 15 — Local HTTP Reverse-Proxy Sidecar (`ctxir proxy`) & CLI Exact BPE**:
  - Added zero-dependency `CtxirProxyServer`, `ProxyConfig`, `ProxyMetrics`, and `heal_proxy_payload` in `ctxir.proxy` plus `ctxir proxy` CLI subcommand (`http://127.0.0.1:8787`).
  - Auto-heals `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` (including SSE streaming pass-through, Anthropic `cache_control` + `anthropic-beta` header injection, `X-Ctxir-*` observability response headers, `/health`, and `/metrics`) so Node, Go, Java, Rust, Ruby, Python, or `curl` clients gain KV-cache protection via a single `BASE_URL` change.
  - Added `--tiktoken <path>` and `--per-block-overhead <n>` flags to `ctxir tokens` in both the standalone Rust binary (`ctxir-cli`) and Python CLI (`ctxir`).

### Security & Dependency Compatibility
- Audited all Rust and Python dependencies against RUSTSEC advisories while preserving backward compatibility with non-vulnerable releases:
  - Upgraded `pyo3` in `ctxir-py` from `0.23` to `>=0.29, <0.31` (resolving latest `0.30.1`, migrating `.downcast()` → `.cast()`, patching `RUSTSEC-2025-0020`, `RUSTSEC-2026-0176`, and `RUSTSEC-2026-0177`, while keeping `abi3-py310` universal wheel compatibility across Python 3.10–3.14+).
  - Tightened `serde_json` floor in `Cargo.toml` to `>=1.0.157` (patching `RUSTSEC-2026-0650` and `RUSTSEC-2026-0659`).
  - Verified `blake3` (`>=1.5`, locked `1.8.9`), `serde` (`>=1.0`, locked `1.0.230`), `thiserror` (`>=2.0`, locked `2.0.21`), and zero-dependency Python core (`>=3.10`, excluding EOL Python 3.9).

## [0.3.0] - 2026-12-22

Universal Python `abi3-py310` wheels (Python 3.10–3.14+), automated GitHub Release publishing on version tags, and zero-dependency exact Rust BPE tokenization.

### Added
- **Phase 14 — Universal `abi3-py310` Wheels, Automated Releases & Native Rust BPE Tokenizer**:
  - Enabled PyO3 `abi3-py310` limited-API builds so each OS (`ubuntu-latest`, `macos-latest`, `windows-latest`) ships a single universal `cp310-abi3` wheel compatible across Python 3.10, 3.11, 3.12, 3.13, and 3.14+.
  - Added automated `publish_release` job to `.github/workflows/release.yml` that aggregates all platform `cp310-abi3` wheels + sdist and publishes a GitHub Release with attached assets automatically on every `v*` tag.
  - Implemented zero-dependency pure-Rust `BpeTokenizer` in `ctxir-core` (and exposed in `ctxir._core` / `ctxir`) with RFC 4648 base64 `.tiktoken` vocabulary parsing (`from_tiktoken_str`, `from_tiktoken_file`), `from_ranks` (compatible with `tiktoken.Encoding._mergeable_ranks`), greedy lowest-rank BPE merging (`encode`, `decode`, `decode_utf8`), and direct `TokenCounter` / `ContextFrame.count_tokens(profile=bpe)` integration.

## [0.2.0] - 2026-12-22

Universal multi-provider release with zero-dependency SDK & framework drop-in wrappers, AWS Bedrock Converse + SigV4, OpenAI Responses API, multimodal `Media` blocks, and hardened cross-OS CI/release workflows.

### Added
- **Phase 11 — Universal Protocols & Multimodal `Media`**: OpenAI Responses API (`/v1/responses`) compiler (`openai_responses`), content-hashed multimodal `Media` blocks (`with_media()`), and one-line `ProviderEndpoint` presets for DeepSeek, OpenRouter, Azure OpenAI, Groq, Together, xAI, and generic `openai_compatible` gateways.
- **Phase 12 — AWS Bedrock Converse & Pure-Stdlib SigV4**: Native `bedrock_converse` compiler emitting `cachePoint` breakpoints across `system` and `toolConfig`, zero-dependency pure-stdlib `sign_aws_sigv4` signer, `ProviderEndpoint.bedrock()`, and Bedrock Converse response/usage/`toolUse`/`reasoningContent` parsing.
- **Phase 13 — Drop-In SDK & Framework Integrations**: Zero-dependency duck-typed adapters in `ctxir.integrations`:
  - `wrap_openai_client` / `CtxirOpenAIClient` (sync & async `OpenAI` / `AsyncOpenAI` for both `chat.completions.create` and `responses.create`)
  - `wrap_anthropic_client` / `CtxirAnthropicClient` (sync & async `Anthropic` / `AsyncAnthropic` with automatic 4-breakpoint `cache_control` and `anthropic-beta` header merging)
  - `CtxirLangChainRunnable` & `langchain_messages_to_dicts` (LCEL `|` pipe composition, `BaseMessage` duck-typing, `.invoke()`, `.ainvoke()`, `.batch()`)
  - `CtxirAgentsHook` (OpenAI Agents SDK / Responses-style `(instructions, items, tools)` hook)

### Fixed & Improved
- Upgraded GitHub Actions CI & Release workflows to Node 24-native actions (`actions/checkout@v7`, `actions/setup-python@v7`, `actions/upload-artifact@v7`).
- Fixed Python CI installation (`python -m pip install --no-build-isolation -e .`) and scoped Release Wheels to 1 runner per OS (`ubuntu-latest`, `windows-latest`, `macos-latest`) to prevent macOS arm64 queue quota timeouts.
- Added per-call `model`, `provider`, `max_tokens`, `temperature`, and `anthropic_cache_ttl` overrides to `ContextMiddleware.prepare(...)`.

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
