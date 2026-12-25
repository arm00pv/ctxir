# `ctxir` — Prefix-Cache-Safe Context IR & AI FinOps Platform

[![CI](https://github.com/arm00pv/ctxir/actions/workflows/ci.yml/badge.svg)](https://github.com/arm00pv/ctxir/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ctxir?label=PyPI&color=3775A9)](https://pypi.org/project/ctxir/)
[![npm](https://img.shields.io/npm/v/%40ctxir%2Fsdk?label=npm%20%40ctxir%2Fsdk&color=CB3837)](https://www.npmjs.com/package/@ctxir/sdk)
[![crates.io](https://img.shields.io/crates/v/ctxir-core?label=crates.io&color=DEA584)](https://crates.io/crates/ctxir-core)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Runtime Deps: Zero](https://img.shields.io/badge/runtime%20deps-0%20(Python%20%7C%20TS%20%7C%20VSCode)-brightgreen.svg)](SECURITY.md)
[![GHCR Sidecar](https://img.shields.io/badge/ghcr.io-arm00pv%2Fctxir-orange.svg)](https://github.com/arm00pv/ctxir/pkgs/container/ctxir)

`ctxir` is a zero-dependency **Context Intermediate Representation (IR)**, **prefix-cache auto-healing gateway**, and **AI FinOps platform** powered by Rust (`ctxir-core`) with Python, TypeScript (`@ctxir/sdk`), VS Code/Cursor (`ctxir-vscode`), and Kubernetes Helm bindings — making multi-agent AI pipelines **deterministic, cache-hit-stable, and up to 90% cheaper** across OpenAI, Anthropic, Gemini, DeepSeek, AWS Bedrock, OpenRouter, `vLLM`, `SGLang`, and Ollama.

### Measured Live Results (Reproducible in [`examples/`](examples/))

| Environment / Model | Metric | Before `ctxir` | With `ctxir` |
| --- | --- | ---: | ---: |
| **Cloud 763B** (`deepseek-v4.1-flash:1214-cloud`) | Real Cloud KV-Cache Hit Rate | `0.0%` | **`96.6%`** |
| **Cloud 763B Tool Loop** (Round 2) | Time-To-First-Token (TTFT) | Baseline | **`-62.6%`** |
| **Zero-Rewrite Drop-In Middleware** (`ContextMiddleware`) | Real Cloud KV-Cache Reuse | `0.0%` | **`94.3%`** |
| **Local Native Ollama** (`lfm3-omni`) | Steady-State TTFT | Baseline | **`-59.2%`** |

> Try the full 4-layer stack offline in 2 seconds (no API key required): `python examples/phase41_full_stack_showcase.py`
> Interactive FinOps ROI Calculator & Product Site: **https://arm00pv.github.io/ctxir/**

## Why `ctxir`?

Modern inference engines save 50–90% on GPU prefill compute and API costs by reusing KV caches across turns and forked sub-agents. Yet application code routinely destroys cache hit rates by:
- Injecting volatile timestamps or request IDs above system prompts
- Serializing MCP / tool schemas in non-deterministic dict or discovery order
- Mutating early context blocks or fetching RAG slices in non-deterministic order
- Passing uncompacted 100k-token transcripts into lightweight sub-agents

`ctxir` fixes this at the **data-structure level** by modeling context as five strictly ordered **Cache Strata** (from most-immutable to most-volatile):

1. `pinned_prefix` — fleet/tenant system instructions & static specs
2. `tool_set` — deterministically sorted tool / MCP definitions & canonical JSON schemas
3. `memory_slice` — shared RAG / provenance-tagged memory slices
4. `turn` — append-only conversation & tool-call history
5. `ephemeral` — volatile per-request metadata (timestamps, request IDs), **always emitted last**

## Roadmap

- **Phase 1 (Done):** Core Rust Context IR (`ctxir-core`), canonical JSON/tool serialization, BLAKE3 cumulative prefix-hash chains, divergence diagnostics, and PyO3 Python bindings (`ctxir`).
- **Phase 2 (Done):** Static & sequence cache-bust linter (`lint()`, `lint_sequence()`) and multi-agent LRU KV-cache simulator (`PrefixCacheSimulator`, `compare_workloads()`, `PricingModel`) with runnable cost benchmarks.
- **Phase 3 (Done):** Token/dollar budget enforcement (`BudgetPolicy`, `BudgetLedger`), prefix-cache-aware compaction policies (`CheckpointBatch`, `SummarizeOldestTurns`, `TruncateToolOutputs`, `PruneMemoryThenTurns`), and sub-agent context slicing (`SlicePolicy`, `slice_for_subagent()`).
- **Phase 4 (Done):** Provider & MCP compilers (`parse_mcp_tools()`, `with_mcp_tools()`, `compile()`, `CompileOptions`) targeting OpenAI, Anthropic (with explicit `cache_control` breakpoints), Gemini, and vLLM/`llm-d` (with KV-cache affinity routing headers).
- **Phase 5 (Done):** Typed execution budgets (`ExecutionBudget`, `ExecutionTracker`, `ExecutionState`, `StepOutcome`) and adaptive decision-model escalation (`EscalationRouter`, `ModelCandidate`, `TaskSignals`, `EscalationPolicy`, `RoutingDecision`) with warm-cache hysteresis, budget-pressure de-escalation, and live local Ollama support.
- **Phase 6 (Done):** Serializable IR snapshots (`to_json()`, `from_json()`), calibrated & pluggable tokenizers (`TokenizerProfile`, `TokenCounter`, Python `tiktoken`/callable hook), and CI-ready CLI (`ctxir-cli` Rust binary & `ctxir` / `python -m ctxir` Python CLI).
- **Phase 7 (Done):** Live provider runtime adapters (`ProviderEndpoint`, `execute_compiled`, `StdlibHttpTransport`, `MockHttpTransport`), full-stack `AdaptiveSession` runner (auto-lint, auto-compact, forward warm-cache prediction, auto-escalation retry), release wheel workflow, and persistent engineering research notes ([docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md)).
- **Phase 8 (Done):** Streaming SSE TTFT measurement (`execute_compiled_stream`), async runtime (`AsyncAdaptiveSession`, `async_execute_compiled`), multi-agent parallel fan-out (`fan_out_subagents`, `async_fan_out_subagents`), structured JSONL trace telemetry (`TraceRecorder`), and live head-to-head TTFT benchmark (measured **59.2% real TTFT reduction** on native Ollama `lfm3-omni`).
- **Phase 9 (Done):** Multi-provider SSE + tool-call/reasoning parsing (OpenAI/Anthropic/Gemini/Ollama), prefix-cache-safe `ToolRegistry` & `AgentToolLoop`, OpenTelemetry OTLP/JSON span export, and live cloud verification on `deepseek-v4.1-flash:1214-cloud` (763B cloud model: **0.0% → 96.6% real cloud-reported KV-cache hit rate**, **-45.3% steady-state TTFT**, **-62.6% tool-loop round-2 TTFT**).
- **Phase 10 (Done — `v0.1.0`):** Drop-in legacy pipeline middleware (`messages_to_frame`, `ContextMiddleware` auto-healing volatile system lines into `Ephemeral` — measured **94.3% real cloud KV-cache reuse** on `deepseek-v4.1-flash:1214-cloud` with zero app rewrite), direct OTLP HTTP push (`TraceRecorder.push_otlp()`), and [CHANGELOG.md](CHANGELOG.md).
- **Phase 11 (Done):** Universal protocol coverage (OpenAI Chat, OpenAI Responses `/v1/responses`, Anthropic Claude, Google Gemini, DeepSeek, OpenRouter, Azure OpenAI, Groq, Together, xAI, Ollama/vLLM, and `openai_compatible`), content-hashed multimodal `Media` blocks (`with_media()`), and cross-OS CI matrix (Linux, macOS, Windows).
- **Phase 12 (Done):** Native AWS Bedrock Converse compiler (`bedrock_converse` with `cachePoint` breakpoints), zero-dependency pure-stdlib AWS SigV4 request signer (`sign_aws_sigv4`, `ProviderEndpoint.bedrock()`), and hardened cross-OS CI & release workflows.
- **Phase 13 (Done — `v0.2.0`):** Zero-dependency drop-in SDK & framework adapters (`wrap_openai_client`, `wrap_anthropic_client`, `CtxirLangChainRunnable`, `CtxirAgentsHook`), Node 24 CI/Release upgrades, and `v0.2.0` multi-OS wheel release.
- **Phase 14 (Done — `v0.3.0`):** Universal Python `abi3-py310` wheels (Python 3.10–3.14+), automated GitHub Release asset publishing on `v*` tags, and zero-dependency pure-Rust `BpeTokenizer` (`.tiktoken` & mergeable-rank tables integrated directly with `ContextFrame.count_tokens()`).
- **Phase 15 (Done — `v0.4.0`):** Zero-dependency HTTP reverse-proxy sidecar (`ctxir proxy` / `CtxirProxyServer` supporting OpenAI Chat, OpenAI Responses, Anthropic Messages, SSE streaming, `/health`, and `/metrics`), CLI `--tiktoken` BPE counting in both Rust and Python CLIs, and security-audited dependency floors (`pyo3 >=0.29,<0.31` / `0.30.1`, `serde_json >=1.0.157`, Python `>=3.10` `abi3-py310`).
- **Phase 16 (Done — `v0.5.0`):** Prometheus `/metrics/prometheus` exposition with per-protocol counters, container-ready `ProxyConfig.from_env()`, multi-stage non-root sidecar `Dockerfile` + `deploy/docker-compose.yml`, and automated `cargo audit --deny warnings` CI security gate.
- **Phase 17 (Done — `v0.6.0`):** Pre-built Grafana dashboard ([deploy/grafana-dashboard.json](deploy/grafana-dashboard.json)), hardened Kubernetes sidecar manifest ([deploy/k8s-sidecar.yaml](deploy/k8s-sidecar.yaml)), and opt-in PyPI Trusted Publisher & GHCR sidecar image workflows.
- **Phase 18 (Done — `v0.7.0`):** Standalone zero-dependency native Rust `ctxir-proxy` sidecar binary (`crates/ctxir-proxy`), built-in `ctxir update` CLI self-updater, one-command install/update scripts ([scripts/install.sh](scripts/install.sh), [scripts/install.ps1](scripts/install.ps1)), and standalone Linux/Windows binary release archives.
- **Phase 19 (Done — `v0.8.0`):** Built-in zero-dependency Web UI (`GET /ui`) and interactive Prefix-Heal Playground (`POST /ui/inspect`) served directly by both Python `ctxir proxy` and native Rust `ctxir-proxy`, with live hit-ratio gauge, sanitized `recent_events` feed, and one-click public release update checks.
- **Phase 20 (Done — `v0.9.0`):** Multi-replica BLAKE3 Rendezvous (HRW) KV-cache affinity routing (`--upstreams` / `CTXIR_UPSTREAMS`, `rank_replicas_hrw`), automatic ordered failover, upstream `X-Ctxir-Affinity-Key` / `X-Ctxir-Stable-Prefix-Hash` forwarding for `llm-d`/vLLM/SGLang, per-replica Prometheus & `/ui` telemetry, and `crates.io`/PyPI metadata polish.
- **Phase 21 (Done — `v1.0.0` Stable):** Active background replica health probing (`--health-interval`, `--health-path`, `CTXIR_HEALTH_INTERVAL_S`) with proactive healthy-first HRW routing and automatic recovery, `ctxir_proxy_replica_healthy` Prometheus gauge, live green/red replica dots in `/ui`, and stable `1.0.0` production release.
- **Phase 22 (Done — `v1.1.0`):** Native pure-Rust `rustls` HTTPS upstream support (default-enabled `tls` feature with Mozilla `webpki-roots`), HTTP/1.1 `Transfer-Encoding: chunked` JSON & SSE response decoding in standalone `ctxir-proxy`, active HTTPS health probing, and live automated GHCR sidecar publishing (`ghcr.io/arm00pv/ctxir`).
- **Phase 23 (Done — `v1.2.0`):** Enterprise internal-PKI custom PEM CA bundle support (`--ca-cert` / `CTXIR_CA_CERT`) across both Rust `ctxir-proxy` and Python `ctxir proxy`, plus a hardened Kubernetes Helm v3 chart ([charts/ctxir-proxy](charts/ctxir-proxy)) with optional `ServiceMonitor`, `PodDisruptionBudget`, and Grafana dashboard ConfigMap.
- **Phase 24 (Done — `v1.3.0`):** Native non-blocking OpenTelemetry OTLP/JSON span push (`--otlp-endpoint` / `CTXIR_OTLP_ENDPOINT`) in both Rust `ctxir-proxy` and Python `ctxir proxy`, plus automated OCI Helm chart publishing to `oci://ghcr.io/arm00pv/charts/ctxir-proxy`.
- **Phase 25 (Done — `v1.4.0`):** SaaS OTLP auth headers (`--otlp-headers` / `CTXIR_OTLP_HEADERS`, secret-backed in Helm) and per-tenant token-bucket rate limiting (`--rate-limit-rpm` / `--rate-limit-burst`, HTTP 429 + `Retry-After` + `X-RateLimit-*`) across Rust `ctxir-proxy` and Python `ctxir proxy`.
- **Phase 26 (Done — `v1.5.0`):** Constant-time inbound proxy authentication (`--proxy-api-key` / `CTXIR_PROXY_API_KEY` with dual-header `X-Ctxir-Api-Key` stripping) and per-tenant rolling UTC-day input token quota enforcement (`--tenant-daily-tokens` / `CTXIR_TENANT_DAILY_TOKENS`) with live per-tenant usage headers and Prometheus gauges.
- **Phase 27 (Done — `v1.6.0`):** Machine-readable OpenAPI 3.1.0 contract (`GET /openapi.json` & [docs/openapi.json](docs/openapi.json)), optional browser/IDE extension CORS (`--cors-origin` / `CTXIR_CORS_ORIGIN`), and zero-dependency TypeScript/JavaScript companion SDK ([sdks/ts](sdks/ts), `@ctxir/sdk`) with drop-in OpenAI/Anthropic JS `fetch` adapters.
- **Phase 28 (Done — `v1.7.0`):** Per-tenant JSON policy tiers (`--policy-file` / `CTXIR_POLICY_FILE` for per-tenant `rpm`, `burst`, `daily_tokens`, and `allowed_models` returning HTTP `403 Forbidden`) and non-blocking HMAC-SHA256 signed governance webhooks (`--webhook-url` / `--webhook-secret` emitting `quota_exceeded`, `rate_limited`, `policy_denied`, and `replica_failover` events, verified via WebCrypto `verifyWebhookSignature()` in `@ctxir/sdk`).
- **Phase 29 (Done — `v1.8.0`):** Live zero-downtime policy hot-reload (authenticated `POST /admin/policy/reload` + `--policy-watch-interval` / `CTXIR_POLICY_WATCH_INTERVAL_S` with atomic rollback on invalid JSON & `"policy_reloaded"` webhook) and crash-safe persistent daily tenant quota snapshots (`--state-file` / `CTXIR_STATE_FILE` + Helm `proxy.statePersistence`).
- **Phase 30 (Done — `v1.9.0`):** Authenticated admin governance APIs (`GET /admin/policy`, `GET /admin/tenants`), live Tenant Governance & One-Click Policy Reload panel in the built-in `/ui` Web Dashboard, OpenAPI 3.1 schemas, and typed `client.getPolicy()` / `client.getTenants()` in `@ctxir/sdk`.
- **Phase 31 (Done — `v1.10.0`):** Per-tenant FinOps USD cost & KV-cache prefix savings attribution (`X-Ctxir-Est-Cost-Usd`, `X-Ctxir-Est-Savings-Usd`, per-tenant & total USD gauges in `/admin/tenants`, `/metrics`, Prometheus, persistent `--state-file` v2 snapshots, `/ui` Governance Panel, and `@ctxir/sdk`).
- **Phase 32 (Done — `v1.11.0`):** Configurable provider pricing profiles (`--pricing-profile vllm|openai|anthropic` / `CTXIR_PRICING_PROFILE`) and hard per-tenant rolling UTC-day USD spend caps (`daily_budget_usd` in `--policy-file` & `--tenant-daily-budget-usd`, HTTP `429`, `"budget_exceeded"` webhooks, `X-Ctxir-Tenant-Budget-*` headers, and `CtxirHttpError.isBudgetExceeded` in `@ctxir/sdk`).
- **Phase 33 (Done — `v1.12.0`):** Per-model custom USD pricing overrides (`model_pricing` in `--policy-file` with exact & trailing-`*` wildcard matching, live hot-reloadable) and sanitized JSONL governance audit logging (`--audit-log` / `CTXIR_AUDIT_LOG`, `ctxir_proxy_audit_events_written_total`, Helm `proxy.auditLog`).
- **VS Code / Cursor Extension ([extensions/vscode](extensions/vscode)) & Distribution Guide ([docs/PUBLISHING.md](docs/PUBLISHING.md)):** Live KV-cache status bar gauge, Telemetry & FinOps + Tenant Governance sidebar views, OS Keychain API key storage, one-click `POST /ui/inspect` selection auto-heal preview, Apache-2.0 `LICENSE`, and pre-wired multi-registry publishing workflows (`release.yml`: PyPI, npm, crates.io, VS Code Marketplace, Open VSX, `SHA256SUMS.txt`).
- **Product Ecosystem Architecture ([docs/ECOSYSTEM_ARCHITECTURE.md](docs/ECOSYSTEM_ARCHITECTURE.md)):** Visual blueprint, GitHub multi-repo topology, and viability study for the trademark-safe `ctxir-*` product suite (`ctxir-gate`, `ctxir-flow`, `ctxir-desk`, `ctxir-pulse`, `ctxir-mesh`).
- **Layer 2 Product #1 — `ctxir-gate` ([actions/ctxir-gate](actions/ctxir-gate)):** Cache-aware prompt & USD regression CI gate (`ctxir gate` CLI + reusable GitHub Action PR bot) comparing candidate vs baseline traces, flagging prefix divergence and lint errors, and quantifying auto-heal savings.
- **Layer 2 Product #2 — Standalone `ctxir-flow` ([arm00pv/ctxir-flow](https://github.com/arm00pv/ctxir-flow), [packages/ctxir-flow](packages/ctxir-flow)):** Standalone 15-line prefix-native multi-agent workflow framework built directly on `ctxir>=1.18.0` (zero other runtime deps) featuring decorator-driven `@flow.agent` & `@flow.tool`, typed `@dataclass`/Pydantic `output_type=` auto-healing retries, `HybridModel` local-Ollama-to-cloud spillover, built-in `ctxir-flow init|inspect|gate|bench` CLI, and verified **92.0–92.8% warm KV-cache hit rates** on live 763B cloud models (`deepseek-v4.1-flash:1214-cloud`), paired with TypeScript `PrefixFlow` in `@ctxir/sdk`.
- **Layer 2 Product #3 — `ctxir-desk` ([apps/ctxir-desk](apps/ctxir-desk)):** Lightweight Tauri v2 desktop workbench scaffold wrapping `ctxir-proxy` + zero-build UI shell + Flatpak/Flathub AppStream manifest.
- **Layer 3 MVP — `ctxir-pulse` (`ctxir pulse` / `CtxirPulseServer`):** Zero-dependency SQLite-backed multi-cluster FinOps collector & policy control plane ingesting OTLP spans (`/ingest/otlp`), HMAC-SHA256 verified webhooks (`/ingest/webhook`), and zero-PII audit JSONL (`/ingest/audit`), with time-windowed `/api/summary?since_hours=`, `/metrics/prometheus`, outbound alert routing (`--alert-webhook-url`, `--alert-min-hit-ratio`), centralized `POST /api/policies/push` live reload, and built-in `/ui`.
- **Layer 3 Infrastructure — `ctxir-mesh` (`MeshClusterRouter`, `MeshNode`):** Distributed region-aware, load-shedding BLAKE3 HRW KV-affinity router with hot-prefix TTL residency tracking, KEDA/HPA GPU autoscaling advisor (`evaluate_scaling()`), and Prometheus exposition.
- **MCP Tool Stability — `ctxir-mcp` (`ctxir mcp pin|check|proxy`, `McpSchemaRegistry`, `McpJsonRpcInterceptor`, `McpHttpProxyServer`, `run_mcp_stdio_proxy`):** Deterministic MCP/OpenAI/Anthropic tool & nested JSON Schema canonicalizer across both Python and native Rust (`ctxir-cli mcp`), `ctxir-mcp.lock.json` BLAKE3 lockfile & drift detector (`added`/`removed`/`modified`), and live transparent stdio & HTTP JSON-RPC 2.0 `tools/list` proxy bridges with strict lock blocking (`-32001`).
- **Active Prefix Intelligence (`PrefixDiffHealer`, `--compact-tool-chars`, `--compact-above-tokens`, `--prefix-affinity-queue`, `--inject-stream-usage`, `avg_ttft_ms`):** Zero-regex stateful line-diff system-prompt healer (`PrefixDiffHealer`, on by default) that automatically discovers and relocates *any* mutating harness header lines (`Step N of 10`, `Dirty files: ...`, `Tool budget: ...`) to recover real KV-cache reuse (**2.29x faster prefill** on local Ollama `lfm3:latest`, **-17.7% cloud latency** on `deepseek-v4.1-flash:1214-cloud`); opt-in epoch-pinned `role: "tool"` compaction with sticky `--compact-above-tokens` `num_ctx` guard (**-87.5% to -88.0% prompt tokens**, **3.58x faster prefill**); opt-in `--prefix-affinity-queue` single-slot multi-agent coalescing (**-32.3% prefill compute** on interleaved agents); opt-in `--inject-stream-usage` for SSE real `cached_tokens`; and measured upstream `avg_ttft_ms` across Rust & Python proxies.
- **Local-to-Cloud Spillover & `ctxir-pulse` Anomaly Alerts (`--fallback-upstream`, `--spillover-above-tokens`, `--fallback-model`, `--alert-max-tenant-cost-usd`, `--alert-max-latency-ms`):** Keep short turns free on local Ollama while transparently spilling oversized contexts or `502`/`503`/`504` primary outages to a cloud fallback upstream/model (`X-Ctxir-Spillover`, `ctxir_proxy_spillover_requests_total`), paired with real-time per-tenant USD spend cap and span-latency anomaly webhook alerts in `ctxir-pulse`.
- **Harness Diagnostics & Keep-Alive (`ctxir doctor`, `--debug-requests`):** Preflight diagnostic CLI (`ctxir doctor --upstream ... --proxy ...`) catching IPv6/WSL2 `localhost` traps, upstream model catalog issues, and lossless multi-turn `tool_calls` healing; RFC 9112 HTTP/1.1 Keep-Alive connection reuse in native Rust `ctxir-proxy`; and sanitized metadata-only `--debug-requests` (`CTXIR_DEBUG_REQUESTS=1`) stderr diagnostics across Rust & Python proxies.
- **Live OS Package Managers ([packaging/](packaging/)):** Live **Homebrew Tap** (`brew tap arm00pv/tap && brew install ctxir`) and **Scoop Bucket** (`scoop bucket add arm00pv https://github.com/arm00pv/scoop-bucket && scoop install ctxir`), plus automated `publish_taps` CI release updates and Winget/AUR/Flatpak manifests generated via [scripts/generate_manifests.py](scripts/generate_manifests.py).

## Quickstart

### One-Command Install & Self-Update (Public GitHub Releases)
```bash
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/arm00pv/ctxir/main/scripts/install.sh | sh

# Windows PowerShell
irm https://raw.githubusercontent.com/arm00pv/ctxir/main/scripts/install.ps1 | iex

# Upgrade anytime via built-in CLI (no manual re-download):
ctxir update --check
ctxir update

# Start the prefix-cache reverse proxy with built-in Web UI at http://127.0.0.1:8787/ui
ctxir proxy --port 8787 --upstream http://127.0.0.1:11434

# Or run the standalone native Rust binary directly against cloud HTTPS APIs (TLS 1.2/1.3 via rustls):
ctxir-proxy --port 8787 --upstream https://api.openai.com

# Or pull the prebuilt non-root container sidecar from GHCR:
docker run --rm -p 8787:8787 -e CTXIR_UPSTREAM=https://api.openai.com ghcr.io/arm00pv/ctxir:latest

# Or deploy on Kubernetes with Helm directly from GHCR OCI (zero git clone required):
helm upgrade --install ctxir-proxy oci://ghcr.io/arm00pv/charts/ctxir-proxy --namespace ai-infra --create-namespace

# Multi-replica KV-cache-aware Rendezvous (HRW) routing with active health probing & failover:
ctxir proxy --port 8787 --upstreams http://gpu-1:8000,http://gpu-2:8000,http://gpu-3:8000 --health-interval 5
```

### Rust
```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p ctxir-core
cargo run -p ctxir-cli -- --help
```

### Python (via `uv` + `maturin`)
```bash
uv venv
uv pip install maturin pytest
.venv/bin/maturin develop
.venv/bin/pytest -v
.venv/bin/python examples/fleet_benchmark.py
.venv/bin/python examples/phase3_budget_slice_demo.py
.venv/bin/python examples/phase4_provider_compilers.py
.venv/bin/python examples/phase5_adaptive_escalation_demo.py
# Optional: run Phase 5 or Phase 7 live against native local Ollama (http://127.0.0.1:11434)
.venv/bin/python examples/phase5_adaptive_escalation_demo.py --live-ollama
.venv/bin/python examples/phase7_live_session_demo.py --live-ollama --force-first-retry
.venv/bin/python examples/phase8_live_effectiveness_benchmark.py --live-ollama
.venv/bin/python examples/phase9_cloud_tool_loop_demo.py --live-cloud
.venv/bin/python examples/phase10_dropin_autoheal_demo.py --live-cloud
.venv/bin/python examples/phase11_universal_protocols_demo.py --live-cloud
.venv/bin/python examples/phase12_bedrock_converse_demo.py
.venv/bin/python examples/phase13_framework_integrations_demo.py
.venv/bin/python examples/phase14_bpe_abi3_demo.py
.venv/bin/python examples/phase15_proxy_sidecar_demo.py
.venv/bin/python examples/phase16_prometheus_observability_demo.py
# Start language-agnostic HTTP reverse proxy sidecar (OpenAI/Anthropic/Ollama):
# .venv/bin/ctxir proxy --port 8787 --upstream http://127.0.0.1:11434
# CLI (lint, diff, sim, compile, tokens, proxy)
.venv/bin/ctxir --help
```

## Built on `ctxir` (Ecosystem)

- **[`arm00pv/ctxir-flow`](https://github.com/arm00pv/ctxir-flow)** (`packages/ctxir-flow/`) — Standalone prefix-native multi-agent workflow framework in Python + TypeScript (`@ctxir/flow`) with live MCP mounting, real-time TTFT streaming, `HybridModel` local-to-cloud spillover, and built-in `ctxir-flow review` Git PR reviewer built on `ctxir>=1.18.0`.
- **[`arm00pv/ctxir-gate`](https://github.com/arm00pv/ctxir-gate)** (`actions/ctxir-gate/`) — Standalone GitHub Action (`uses: arm00pv/ctxir-gate@v1`) gating PRs on KV-cache hit rate & USD cost regressions across both `ctxir` frame traces and `ctxir-flow.trace.v1` runs.
- **[`arm00pv/ctxir-desk`](https://github.com/arm00pv/ctxir-desk)** (`apps/ctxir-desk/`) — Standalone cross-OS desktop workbench (`Tauri v2` + `Flatpak` + instant `ctxir-desk` launcher) bundling `ctxir-proxy`, Active Prefix Intelligence KPIs, compaction preview playground, and `ctxir-flow` trace inspector.
- **[`arm00pv/ctxir-pulse`](https://github.com/arm00pv/ctxir-pulse)** (`packages/ctxir-pulse/`) — Standalone AI FinOps collector, multi-cluster fleet registry, executive ROI/CSV reporting API, centralized policy broadcast control plane, and dark glassmorphic `/dashboard` built on `ctxir>=1.18.0`.
- **[`arm00pv/homebrew-tap`](https://github.com/arm00pv/homebrew-tap)** & **[`arm00pv/scoop-bucket`](https://github.com/arm00pv/scoop-bucket)** — Native macOS/Linux Homebrew and Windows Scoop distribution taps synced automatically on every release.

See [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md) for architecture internals, live benchmark traces, and local build/troubleshooting notes.
