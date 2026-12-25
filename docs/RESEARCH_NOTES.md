# `ctxir` Engineering & Research Notes

> **Purpose:** Permanent architectural memory, step-by-step execution traces, empirical benchmarks, and a complete log of real bugs & environment pitfalls discovered while building `ctxir` (Phases 1–12). Read this file at the start of any new session before modifying the codebase.

---

## 1. Project Goals & Core Invariants

`ctxir` is a lightweight, framework-agnostic **Context Intermediate Representation (IR)** written in Rust (`ctxir-core`) with PyO3 Python bindings (`ctxir-py` / `ctxir`) and a standalone CLI (`ctxir-cli`).

Its core design thesis is that **KV-cache stability must be enforced at the data-structure level**, not patched ad hoc in prompt strings:

1. **Five Strictly Ordered Cache Strata** (most-immutable → most-volatile):
   - `0: PinnedPrefix` — fleet/tenant system instructions & static specs (`cache_breakpoint=true` by default)
   - `1: ToolSet` — deterministically name-sorted tool / MCP definitions with recursively key-sorted JSON schemas (`cache_breakpoint=true` by default)
   - `2: MemorySlice` — provenance-tagged RAG/shared-memory slices (`MemoryOrdering::SortById` eliminates async fetch ordering jitter; mutable `ttl_secs` is intentionally excluded from canonical hashing)
   - `3: Turn` — append-only conversation & tool-call history (`Role::User`, `Role::Assistant`, `Role::Tool`; avoid `Role::System` here)
   - `4: Ephemeral` — volatile per-request metadata (timestamps, UUIDs, request IDs), **always emitted last** via `upsert_ephemeral()`
2. **Deterministic Canonicalization**:
   - Line endings normalized `\r\n` / `\r` → `\n` everywhere (`normalize_text`).
   - All nested JSON object keys recursively sorted (`to_canonical_json_string`, `canonicalize_json_value`).
   - Cumulative BLAKE3 prefix-hash chain (`compute_prefix_chain`): two frames share KV-cache state through block `i` iff `prefix_hash[i]` matches.
3. **Zero Heavy Rust Core Dependencies**:
   - `ctxir-core` depends only on `blake3`, `serde`, `serde_json`, `thiserror`.
   - `ctxir-cli` depends only on `ctxir-core` + `serde_json`.
   - `python/ctxir/runtime.py` uses Python stdlib `urllib.request` by default with a pluggable `HttpTransport` protocol.

---

## 2. Architecture & Module Map (Phases 1–7)

```text
ctxir/
├── crates/
│   ├── ctxir-core/src/
│   │   ├── block.rs       (Phase 1, 11) Stratum, Role, MediaKind, ToolDef, Provenance, ContextBlock (incl. content-hashed Media)
│   │   ├── canonical.rs   (Phase 1) normalize_text, to_canonical_json_string, estimate_tokens
│   │   ├── context.rs     (Phase 1-11) ContextFrame, MemoryOrdering, fork/fork_through, with_media, JSON snapshots
│   │   ├── error.rs       (Phase 1-3) CtxError (validation, InvalidJson, BudgetExceeded, InvalidPolicy)
│   │   ├── hash.rs        (Phase 1) BLAKE3 prefix chain, PrefixMatch, Divergence diagnostics
│   │   ├── lint.rs        (Phase 2) Static & sequence cache-bust linter (timestamps/UUIDs/mutations)
│   │   ├── sim.rs         (Phase 2) Multi-agent LRU PrefixCacheSimulator, PricingModel, compare_workloads
│   │   ├── budget.rs      (Phase 3) BudgetPolicy, BudgetCheck, CompactionStrategy, BudgetLedger
│   │   ├── slice.rs       (Phase 3) SlicePolicy, slice_for_subagent (KV-preserving sub-agent slicing)
│   │   ├── mcp.rs         (Phase 4) MCP tools/list ingestion, server_prefix, export_mcp_tools
│   │   ├── compile.rs     (Phase 4, 11-12) OpenAI Chat, OpenAI Responses (/v1/responses), Anthropic (cache_control<=4), Gemini, AWS Bedrock Converse (cachePoint), vLLM/DeepSeek/OpenRouter/Azure compilers + multimodal Media compilation
│   │   ├── exec.rs        (Phase 5) Typed ExecutionBudget/Tracker & adaptive EscalationRouter
│   │   └── tokenizer.rs   (Phase 6) Calibrated TokenizerProfile presets & pluggable TokenCounter trait
│   ├── ctxir-py/src/
│   │   ├── lib.rs         (Phase 1-2) PyO3 _core module root + Phase 1/2 bindings
│   │   ├── budget_slice.rs(Phase 3) PyO3 bindings for budgets, compaction, slicing
│   │   ├── compile_mcp.rs (Phase 4) PyO3 bindings for MCP + provider compilers
│   │   ├── exec_router.rs (Phase 5) PyO3 bindings for ExecutionTracker + EscalationRouter
│   │   └── tokenizer_io.rs(Phase 6) PyO3 bindings for TokenizerProfile + callable tokenizers + JSON IO
│   └── ctxir-cli/src/main.rs (Phase 6) Standalone `ctxir` CLI (lint, diff, sim, compile, tokens)
├── python/ctxir/
│   ├── __init__.py        Public Python exports (all 7 phases)
│   ├── _core.pyi          Complete PEP 561 type stubs for Rust extension
│   ├── cli.py / __main__.py (Phase 6) Python CLI (`ctxir` console script & `python -m ctxir`)
│   ├── runtime.py         (Phase 7-9) ProviderEndpoint, execute_compiled, execute_compiled_stream (OpenAI/Anthropic/Gemini SSE + tool_calls + reasoning), AdaptiveSession, AsyncAdaptiveSession
│   ├── orchestrator.py    (Phase 8) Multi-agent parallel fan-out (`fan_out_subagents`, `async_fan_out_subagents`)
│   ├── telemetry.py       (Phase 8-10) Structured JSONL trace recorder + OTLP/JSON export & HTTP `push_otlp()`
│   ├── tools.py           (Phase 9) Canonical `ToolRegistry` & prefix-cache-safe multi-round `AgentToolLoop`
│   ├── adapters.py        (Phase 10) Drop-in `messages_to_frame` auto-healing & `ContextMiddleware` for legacy SDKs
│   └── sigv4.py           (Phase 12) Pure-stdlib AWS Signature Version 4 (SigV4) request signer for Bedrock Converse
├── python/tests/          test_phase1_ir.py .. test_phase12_bedrock.py (39 pytest tests)
└── examples/              fleet_benchmark.py, phase3..phase12 runnable demos & live local/cloud benchmarks
```

---

## 3. Step-by-Step How the Full Pipeline Works (Observed Live Trace)

Below is the exact execution flow inside `AdaptiveSession.step()` verified live against native Windows Ollama (`http://127.0.0.1:11434/v1/chat/completions`) using `lfm3-omni:latest` (fast tier, 1.7B Q4_K_M) and `lfm3-omni:32k` (balanced tier, 1.7B 32k context):

### Step-by-Step Mechanics
1. **Frame Assembly (Phase 1 & 4)**:
   - Static instructions enter `PinnedPrefix`; MCP `tools/list` JSON-RPC payloads are ingested via `with_mcp_tools(..., server_prefix="k8s__")` and deterministically sorted (`k8s__kubectl_get`, `k8s__prom_query`); runbooks enter `MemorySlice` with `memory_ordering="sort_by_id"`.
   - On each turn, `frame.with_turn(turn_id, "user", msg)` appends to `Turn`, and `upsert_ephemeral("clock", ts)` updates the tail without touching `stable_prefix_hash()`.
2. **Static Cache-Bust Lint Gate (Phase 2)**:
   - `working.lint()` checks that no timestamps, UUIDs, or request markers leaked into `PinnedPrefix`/`ToolSet`/`MemorySlice`. With `strict_lint=True`, any error blocks dispatch before spending GPU/API tokens.
3. **Budget Check & Auto-Compaction (Phase 3)**:
   - If `budget_policy` is exceeded, `working.compact(policy, strategy, pricing)` trims old turns/tool outputs while keeping `PinnedPrefix + ToolSet + MemorySlice` prefix hashes intact (`preserved_prefix_blocks`).
4. **Warm-Cache Prediction & Adaptive Routing (Phase 5 & 7)**:
   - `AdaptiveSession._predict_warm_hit_ratio(last_warm_tier, working)` compares the previously sent frame on `last_warm_tier` against the new `working` frame via `prev.compare_prefix(working).prefix_hit_ratio`.
   - `EscalationRouter.decide(working, signals, tracker)` checks:
     - Hard execution budget headroom (`ExecutionTracker.state().can_continue`)
     - Complexity thresholds (`balanced=0.45`, `frontier=0.80`)
     - Escalation triggers (`verification_failed`, `consecutive_errors >= 1`, `prior_confidence < 0.70`)
     - Warm-cache hysteresis (`prefer_warm_cache_margin=0.10`, holding the warm tier when complexity is barely above threshold and predicted hit ratio >= 50%)
     - Budget-pressure downgrade (`budget_pressure >= 0.85`)
5. **Wire Compilation (Phase 4)**:
   - `decision.compile_for_frame(working, max_tokens=96)` emits canonical wire JSON + `x-ctxir-stable-prefix-hash`, `x-ctxir-breakpoint-hash`, and `x-request-affinity-key` headers.
6. **HTTP Execution & Verification Retry (Phase 7)**:
   - `execute_compiled()` posts to `http://127.0.0.1:11434/v1/chat/completions`, measures wall-clock latency, and normalizes token usage.
   - If `verifier(reply)` fails, `StepOutcome(succeeded=False, error_kind="verification_failed")` is recorded in `ExecutionTracker`, and the loop automatically re-routes (escalating `fast → balanced`) and retries once.

### Verified Live Measurements (`examples/phase7_live_session_demo.py --live-ollama --force-first-retry`)
- **Initial calibrated token count** (`openai_cl100k`): `187` tokens across 3 stable blocks (`fleet-sys`, `k8s-mcp`, `rb-kv`).
- **Step 1 (`complexity=0.20`)**:
  - Routed: `use_initial_tier -> lfm3-omni:latest (fast)`
  - Executed: **`24,766 ms`** (cold model load), `in=248 (cached~0)`, `out=44`, `verified=True`
  - Reply: `{"severity": "high", "component": "vllm-worker-3", "action": "Investigate OOMKilled pods and KV cache utilization; consider scaling or pod restarts"}`
- **Step 2, Attempt 1 (`complexity=0.50`, 0.05 above balanced threshold)**:
  - Predicted warm prefix hit on `fast`: **64%** → Routed: **`hold_warm_cache -> lfm3-omni:latest (fast)`**
  - Executed: **`9,391 ms`** (**2.6× faster** than cold load despite 32% longer input `in=327`!), `cached~208`, `verified=False` (forced retry to test escalation)
- **Step 2, Attempt 2 (auto-retry after verification failure)**:
  - Routed: **`escalate -> lfm3-omni:32k (balanced)`** (`verification_failed, consecutive_errors=1`)
  - Executed: **`22,026 ms`** (cold load of `32k` variant), `in=327`, `out=41`, `verified=True`
- **Separate warm-repeat benchmark (`examples/phase5_adaptive_escalation_demo.py --live-ollama`)**:
  - Step 1 (`lfm3-omni:latest` cold): `34,827 ms`
  - Step 2 (`lfm3-omni:latest` warm `hold_warm_cache`): **`4,463 ms`** (**7.8× speedup**)
  - Step 3 (`lfm3-omni:32k` escalated): `19,818 ms`
- **Multi-agent KV-cache simulator (`examples/fleet_benchmark.py`, 20 agents × 5 turns = 100 calls)**:
  - Hit ratio: `0.0% → 96.9%` (`274,423` prefill tokens saved)
  - Cost reduction: **92.0%** (vLLM), **89.1%** (Anthropic-like), **87.1%** (OpenAI-like).
- **Phase 8 Live Empirical Head-to-Head TTFT Benchmark (`examples/phase8_live_effectiveness_benchmark.py --live-ollama`, `lfm3-omni:latest` on native Windows Ollama, ~3,000-token prompts)**:
  - **Naive (volatile timestamp at top of system prompt, `lint_errors=True`)**:
    - Turn 1: `in=2,999 tok`, `TTFT=82,145 ms`, `total=113,113 ms`
    - Turn 2: `in=3,000 tok`, `TTFT=52,118 ms`, `total=68,817 ms`
    - Turn 3: `in=2,996 tok`, `TTFT=47,802 ms`, `total=87,796 ms`
    - Steady-state (turns 2–3) avg TTFT: **`49,960 ms`**
  - **`ctxir` (immutable `PinnedPrefix` + `MemorySlice`, timestamp in `Ephemeral` tail, `lint_errors=False`)**:
    - Turn 1: `in=3,020 tok`, `TTFT=49,780 ms`, `total=84,280 ms`
    - Turn 2: `in=3,021 tok`, `TTFT=21,567 ms`, `total=67,294 ms`
    - Turn 3: `in=3,017 tok`, `TTFT=19,249 ms`, `total=51,255 ms`
    - Steady-state (turns 2–3) avg TTFT: **`20,408 ms`** → **59.2% real TTFT reduction (2.45× faster)** on identical hardware & model!
  - **Multi-Agent Fan-Out (`fan_out_subagents`, 3 sub-agents sliced from a 12-turn parent)**:
    - Prompt tokens cut vs uncompacted parent: `20,475 → 12,374` (**-39.6%**)
    - Real Ollama-reported cached tokens across the 3 workers: `6,551 / 9,905` (**66.1% overall**, i.e., worker 1 cold population + ~99% real KV-cache hits on workers 2 & 3!), `avg_ttft_ms = 22,214 ms`.
  - **Architecture note**: Even on a hybrid SSM/Attention model (`lfm3-omni` in `llama.cpp`), `ctxir` cut real TTFT by 59.2%. On pure Transformer KV-cache engines (`vLLM`, `SGLang`, Anthropic, OpenAI) where full attention KV blocks skip prefill completely, steady-state TTFT & cost reductions reach 70–92%.
- **Phase 9 Live Cloud Model Verification (`examples/phase9_cloud_tool_loop_demo.py --live-cloud`, `deepseek-v4.1-flash:1214-cloud` 763B FP8 cloud model via `127.0.0.1:11434`)**:
  - **Experiment 1 — Live Multi-Round Tool-Calling Loop (`AgentToolLoop` + `ToolRegistry`)**:
    - Round 1: `ttft=1,103 ms`, `total=1,320 ms`, `in=445 (cached=0)`, `out=66`, `tools=['kubectl_get_pods']`
    - Round 2: `ttft=412 ms` (**62.6% faster TTFT, 2.68× speedup**), `total=1,055 ms`, `in=538` with **`cached=384` (71.4% real cloud-reported cached tokens)**, `out=154`, accurately diagnosed `vllm-worker-3` (`OOMKilled`, 4 restarts).
  - **Experiment 2 — Live Cloud Streaming TTFT & Cache-Hit Benchmark (~2,650 tokens, 3 turns)**:
    - **Naive (volatile timestamp in system prompt, `lint_errors=True`)**: Turn 1 `cached=0` (`987 ms`), Turn 2 `cached=0` (`682 ms`), Turn 3 `cached=0` (`608 ms`) → **0.0% cloud cache hit**, steady-state avg TTFT **`645 ms`**.
    - **`ctxir` (immutable prefix + ephemeral tail, `lint_errors=False`)**: Turn 1 `cached=0` (`265 ms`), Turn 2 **`cached=2,560 / 2,651` (96.6% hit, `425 ms`)**, Turn 3 **`cached=2,560 / 2,649` (96.6% hit, `281 ms`)** → **96.6% real cloud-reported KV-cache hit rate**, steady-state avg TTFT **`353 ms` (-45.3% TTFT)**!
    - Note: `2,560 = 40 × 64` confirms exact paged-KV block alignment on the cloud serving cluster!
- **Phase 10 Live Cloud Drop-In Auto-Heal Verification (`examples/phase10_dropin_autoheal_demo.py --live-cloud`, `deepseek-v4.1-flash:1214-cloud`)**:
  - Wrapped a broken legacy OpenAI `messages` list (injecting `Current UTC time: ...` + `request_id=...` at the top of `system` AND reversing tool dicts every turn) in `ContextMiddleware(extract_volatile_ephemerals=True, strict_lint=True)`:
    - Turn 1: extracted 2 volatile lines, `lint_errors=False`, `in=2,444 (cached=0)`, `TTFT=478 ms`
    - Turn 2: extracted 2 volatile lines, `lint_errors=False`, **`cached=2,304 / 2,444` (94.3% hit)**, `TTFT=509 ms`
    - Turn 3: extracted 2 volatile lines, `lint_errors=False`, **`cached=2,304 / 2,443` (94.3% hit)**, `TTFT=1,097 ms`
    - Proves zero-rewrite drop-in auto-healing converts a 0% cache-busting legacy pipeline into **94.3% steady-state real cloud KV-cache reuse** (`2,304 = 36 × 64` paged KV blocks).
- **Phase 11 Universal Protocol Matrix & Cross-OS Verification (`examples/phase11_universal_protocols_demo.py --live-cloud`)**:
  - Single OS-agnostic `ContextFrame` (including content-hashed multimodal `Media` block) compiled cleanly across 10 targets: OpenAI Chat, OpenAI Responses (`/v1/responses`), Anthropic Claude, Google Gemini, DeepSeek API, OpenRouter, Azure OpenAI, Groq, xAI Grok, and Ollama/vLLM.
  - Verified Windows CRLF vs. Unix LF produces bit-identical BLAKE3 `root_prefix_hash()` and compiled JSON; expanded `.github/workflows/ci.yml` to a 3-OS matrix (`ubuntu-latest`, `macos-latest`, `windows-latest`).
  - Live `ProviderEndpoint.openai_compatible("http://127.0.0.1:11434")` check on `deepseek-v4.1-flash:1214-cloud`: `TTFT=600 ms`, `total=929 ms`.

---

## 4. Mistakes Caught, Pitfalls & Lessons Learned (Do Not Repeat!)

| # | Issue / Error Encountered | Root Cause | Permanent Fix / Rule |
|---|---|---|---|
| 1 | **Local `main` diverged from `origin/main` on Phase 2** | Prior session pushed Phase 2 (`b5817ef`) from another context; local checkout was still at Phase 1 (`0a615a4`). | **Always run `git fetch origin` and check `git log --all --oneline -n 5` before writing new code** in a fresh session. |
| 2 | **`http://localhost:11434/v1/chat/completions` timed out (60s & 180s)** | On Windows + WSL2, `localhost` resolved to IPv6 `[::1]:11434` (WSL2 Fedora Ollama running slow CPU models), whereas native Windows Ollama (with GPU + `lfm3-omni`) listens on IPv4 `127.0.0.1:11434`. | **Always default local Ollama URLs to `http://127.0.0.1:11434`** (`ProviderEndpoint.ollama()`), never `localhost`. |
| 3 | **`error: linker link.exe not found` during `cargo test`** | Visual Studio 18 (2026) BuildTools wasn't on default shell `PATH` and wasn't auto-discovered by `rustc` inside restricted shells. | Wrap Cargo/maturin commands in `cmd /c "\"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat\" >nul && ..."`. |
| 4 | **`maturin failed: ...\.venv \python.exe is not a valid python interpreter`** | In Windows `cmd`, `set VIRTUAL_ENV=%CD%\.venv &&` appends a literal trailing space before `&&`! | **Always quote `set` assignments in `cmd`**: `set "VIRTUAL_ENV=%CD%\.venv" &&`. |
| 5 | **PyO3 0.23 vs system Python 3.14** | System default `python` is `3.14.7`, while `pyo3 = "0.23"` natively targets Python `<= 3.13`. | Keep `.venv` pinned to `C:\Python313\python.exe` (`Python 3.13.1`) and set `PYO3_PYTHON=%CD%\.venv\Scripts\python.exe`. |
| 6 | **Untracked `python/ctxir/_core.pdb` after `maturin develop`** | Windows MSVC builds emit `.pdb` symbol files next to `.pyd` extensions. | Added `*.pdb` to `.gitignore`. |
| 7 | **Compaction summary blocks triggering Phase 2 linter warnings** | Emitting a compacted turn digest as `Role::System` in `Stratum::Turn` triggers `UnpinnedSystemTurn` / system-role warnings. | Always emit compaction/handoff digests as `Role::Assistant` (`name="ctxir_compactor"` or `"ctxir_handoff"`) so compacted frames remain 100% lint-clean. |
| 8 | **Warm-cache prediction bug in `AdaptiveSession` (Phase 7)** | Storing Step 1's *historical* cold-start hit ratio (`0.0`) caused Step 2 to think the fast tier had `0%` warm cache and prematurely escalate to `balanced` instead of `hold_warm_cache`. | Predict warm hit ratio **forward** via `last_frame_by_tier[tier].compare_prefix(working).prefix_hit_ratio` *before* calling `router.decide()`. |
| 9 | **False `deescalate_for_budget` label when no higher tier is registered** | In `EscalationRouter::decide`, checking `cand.tier < desired_tier` mislabeled "no `Frontier` candidate registered" as `"deescalate_for_budget"` even at 33% budget pressure. | Track `budget_blocked_higher_tier` explicitly and only emit `DeescalateForBudget` when budget pressure or `can_afford()` actually rejected a higher candidate. |
| 10 | **Anthropic prompt-caching wire rules** | Anthropic enforces a hard limit of 4 `cache_control` breakpoints, strict `tools -> system -> messages` order, alternating `user`/`assistant` roles, and requires `anthropic-beta: extended-cache-ttl-2025-04-11` for `"1h"` TTL. | Enforced automatically in `crates/ctxir-core/src/compile.rs` (`take_breakpoint`, `push_anthropic_message` coalescing, beta header injection). |
| 11 | **GitHub Actions `python` CI job failed on `maturin develop`** | `maturin develop` refuses to run outside an active virtualenv (`Couldn't find a virtualenv or conda environment`), while `actions/setup-python` installs into the runner's base Python. | Use `python -m pip install --no-build-isolation -e .` in `.github/workflows/ci.yml` — works identically on Ubuntu, macOS, and Windows with zero venv path differences. |
| 12 | **GitHub Actions `macos-latest` runner capacity timeouts in `release.yml`** | Spawning 4 simultaneous `macos-latest` arm64 jobs exhausted runner acquisition quota (3 of 4 timed out at 15m while py3.10 succeeded in 53s). | Limit `release.yml` to 1 job per OS (`ubuntu-latest`, `windows-latest`, `macos-latest`) and keep push CI fast & reliable on `ubuntu-latest` + `windows-latest`. |
| 13 | **Multi-stage LCEL pipe double-preparation risk (`CtxirLangChainRunnable`)** | Piping `CtxirLangChainRunnable() \| llm \| parser` would run `ContextMiddleware.prepare()` twice if the second `\|` wrapped another `CtxirLangChainRunnable` around the first. | Return a lightweight `_PipedRunnable` when `self.llm` is already bound so `ContextMiddleware.prepare()` executes exactly once per chain `.invoke()` / `.ainvoke()`. |
| 14 | **Stale `_core.cp313-win_amd64.pyd` shadowed new `abi3` `_core.pyd` on editable upgrade** | CPython's importer prioritizes version-specific `.cp313-win_amd64.pyd` left over from pre-`abi3` `maturin develop` ahead of the universal `_core.pyd`. | Delete stale `python/ctxir/_core.cp*.pyd` (or `_core.cpython-*.so`) whenever migrating a local checkout to `abi3-py310`; verified the resulting single `cp310-abi3` binary loads cleanly on both Python 3.13.1 and Python 3.14.7. |
| 15 | **GitHub hosted `macos-latest` arm64 capacity outage blocked `publish_release`** | Even a single `macos-latest` job in `release.yml` occasionally hits GitHub's 15m hosted macOS arm64 runner acquisition timeout, skipping `publish_release` even after Ubuntu, Windows, and sdist succeeded. | Decoupled macOS wheel building into `.github/workflows/macos-wheel.yml` (triggered on `release: [published]` or `workflow_dispatch`), so `release.yml` reliably builds Linux/Windows `cp310-abi3` + sdist and publishes the GitHub Release in <2m, and `macos-wheel.yml` attaches the macOS arm64 wheel independently. |
| 16 | **Security audit of Rust & Python dependency floors (Phase 15)** | `serde_json <1.0.157` had `RUSTSEC-2026-0650` / `RUSTSEC-2026-0659` and `pyo3 <0.29` had `RUSTSEC-2025-0020` / `RUSTSEC-2026-0176` / `RUSTSEC-2026-0177`. | Raised `serde_json` floor to `"1.0.157"` and upgraded `pyo3` to `">=0.29, <0.31"` (resolving `0.30.1`, migrating `.downcast()` → `.cast()`), while keeping `blake3 = "1.5"`, `serde = "1.0"`, `thiserror = "2.0"`, and Python `>=3.10` (`abi3-py310`) backwards-compatible with all non-vulnerable releases. |
| 17 | **Rustls `ring` deprecation, RFC-5280 self-signed cert check & chunked cloud responses (Phase 22)** | `rustls 0.23.49` deprecates `ClientConfig::builder()` and `ring::default_provider()` (favoring post-quantum `aws-lc-rs`, which needs CMake/NASM on Windows); `rustls-webpki` rejects `CA:TRUE` end-entity certs with `CaUsedAsEndEntity`; cloud HTTPS APIs frequently return `Transfer-Encoding: chunked` JSON & SSE. | Localized `#[allow(deprecated)]` in `tls_crypto_provider()` for portable zero-CMake builds (`ring 0.17.14`), generated a 2-cert RFC-5280 test CA (`CA:TRUE`) + leaf (`CA:FALSE`, valid `2020..2120` to avoid clock skew on CI runners) without pulling `rcgen` into `Cargo.lock`, and added `read_chunked_body_to_vec` / `stream_chunked_sse` in `ctxir-proxy`. |
| 18 | **Windows TCP `WinError 10053` RST when returning early `401` on unread POST body (Phase 26)** | In Python `ThreadingHTTPServer`, closing a socket after writing `401 Unauthorized` while `Content-Length` POST bytes remain unread in the kernel receive buffer triggers a Windows TCP RST that drops the `401` response before `urllib` reads it. | Always drain `self.rfile.read(content_length)` (bounded by `max_body_bytes`) before emitting `401` on `POST` routes in `python/ctxir/proxy.py`, matching Rust `ctxir-proxy`'s `read_http_request` behavior. |

---

## 5. Local Development & Verification Cheatsheet (Windows)

```powershell
# 1. Full Rust clippy + unit tests + CLI help (with VS 18 MSVC BuildTools)
cmd /c "`"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" >nul && set `"PYO3_PYTHON=%CD%\.venv\Scripts\python.exe`" && cargo clippy -p ctxir-core -p ctxir-cli --all-targets --offline -- -D warnings && cargo clippy -p ctxir-py --offline -- -D warnings && cargo test -p ctxir-core --offline"

# 2. Rebuild Python extension + run full pytest suite (Phases 1-7)
cmd /c "`"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" >nul && set `"VIRTUAL_ENV=%CD%\.venv`" && .venv\Scripts\maturin.exe develop --offline && .venv\Scripts\pytest.exe -v"

# 3. Run all offline examples & CLI checks
.venv\Scripts\python.exe examples\fleet_benchmark.py
.venv\Scripts\python.exe examples\phase3_budget_slice_demo.py
.venv\Scripts\python.exe examples\phase4_provider_compilers.py
.venv\Scripts\python.exe examples\phase5_adaptive_escalation_demo.py
.venv\Scripts\python.exe examples\phase7_live_session_demo.py
.venv\Scripts\ctxir.exe --help

# 4. Run live against native Windows Ollama (127.0.0.1:11434, lfm3-omni tiers)
.venv\Scripts\python.exe examples\phase7_live_session_demo.py --live-ollama --force-first-retry
```

*(Note: OneDrive may emit a harmless `hard linking files in the incremental compilation cache failed` warning during incremental Rust builds; it does not affect compilation or clippy `-D warnings`.)*

---

## 6. Phase 28–34 (`v1.7.0`–`v1.12.0`+) & Next Product / Extension Platform Milestones
- **Phase 28 (`v1.7.0`, Done)**: Implemented per-tenant JSON policy tiers (`--policy-file` / `CTXIR_POLICY_FILE` supporting `default` + `tenants` overrides for `rpm`, `burst`, `daily_tokens`, and `allowed_models` with exact/trailing-`*` wildcards and HTTP `403 Forbidden`) and non-blocking background governance webhooks (`--webhook-url`, `--webhook-secret`) signed via zero-crate pure-Rust FIPS 180-4 SHA-256 / RFC 2104 HMAC-SHA256 (`X-Ctxir-Signature-256: sha256=<hex>`, `X-Ctxir-Event: quota_exceeded|rate_limited|policy_denied|replica_failover`), mirrored in Python `ctxir proxy`, Helm (`proxy.policyConfigMap`, `proxy.webhookUrl`, `proxy.webhookSecret`), OpenAPI 3.1, and `@ctxir/sdk` (`verifyWebhookSignature` using WebCrypto `crypto.subtle` + `CtxirHttpError.isPolicyDenied`).
- **Phase 29 (`v1.8.0`, Done)**: Added zero-downtime live policy hot-reload (authenticated `POST /admin/policy/reload` + background `--policy-watch-interval` / `CTXIR_POLICY_WATCH_INTERVAL_S` polling raw policy file bytes so it works reliably across Kubernetes ConfigMap symlink swaps and coarse OS mtime granularity, atomically preserving the last valid policy on malformed JSON and emitting `"policy_reloaded"` webhooks) plus atomic temp-file+rename persistent rolling UTC-day tenant quota snapshots (`--state-file` / `CTXIR_STATE_FILE`, Helm `proxy.statePersistence` with `existingClaim` or `emptyDir` under `readOnlyRootFilesystem: true`, and `client.reloadPolicy()` in `@ctxir/sdk`).
- **Phase 30 (`v1.9.0`, Done)**: Added authenticated read-only governance introspection endpoints (`GET /admin/policy` and `GET /admin/tenants`) across Rust `ctxir-proxy` and Python `ctxir proxy`, upgraded `/ui` (`dashboard.html` & `python/ctxir/ui.py`) with a live Tenant Governance & One-Click Policy Reload panel (using strictly in-memory `X-Ctxir-Api-Key`), updated OpenAPI 3.1.0, and added typed `client.getPolicy()` / `client.getTenants()` to `@ctxir/sdk`.
- **Phase 31 (`v1.10.0`, Done)**: Added FinOps per-tenant USD spend & KV-cache savings attribution using `PrefixCacheSimulator`'s `actual_cost_usd` & `saved_usd`, emitted via `X-Ctxir-Est-Cost-Usd` & `X-Ctxir-Est-Savings-Usd` response headers (CORS-exposed), tracked even for unlimited-quota tenants, persisted across restarts in backwards-compatible `--state-file` v2 snapshots, surfaced in `GET /admin/tenants`, `GET /metrics`, Prometheus (`ctxir_proxy_tenant_cost_usd_today`, `ctxir_proxy_tenant_savings_usd_today`, `ctxir_proxy_total_*`), `/ui` Governance Panel, OpenAPI 3.1.0, and `@ctxir/sdk`.
- **Phase 32 (`v1.11.0`, Done)**: Added configurable provider pricing profiles (`--pricing-profile vllm|openai|anthropic` / `CTXIR_PRICING_PROFILE`) and atomic hard per-tenant rolling UTC-day USD spend caps (`daily_budget_usd` in `--policy-file` + `--tenant-daily-budget-usd` / `CTXIR_TENANT_DAILY_BUDGET_USD`). Unified token-quota + USD-budget checking + cost recording into a single lock-protected `try_consume_usage()` call so rejected requests never leak partial counter mutations and `--state-file` only writes once per allowed request. Added `X-Ctxir-Tenant-Budget-*` headers, `"budget_exceeded"` signed webhook, `ctxir_proxy_budget_exceeded_requests_total`, Helm `proxy.pricingProfile` / `proxy.tenantDailyBudgetUsd`, and `meta.tenantBudget` + `CtxirHttpError.isBudgetExceeded` in `@ctxir/sdk`.
- **Phase 33 (`v1.12.0`, Done)**: Added hot-reloadable per-model custom USD pricing overrides (`model_pricing` map in `--policy-file` with exact + longest trailing-`*` wildcard precedence) and sanitized JSONL compliance audit logging (`--audit-log` / `CTXIR_AUDIT_LOG`, `ctxir_proxy_audit_events_written_total`, Helm `proxy.auditLog` sharing `/var/lib/ctxir` writable volume under `readOnlyRootFilesystem: true`) recording metadata-only governance events (`allowed`, `policy_denied`, `quota_exceeded`, `budget_exceeded`, `rate_limited`, `unauthorized`, `policy_reloaded`) with zero prompt PII or credential leakage.
- **Phase 34 (VS Code / Cursor Extension + Distribution Guide, Done)**: Added the zero-runtime-dependency VS Code / Cursor / Windsurf extension (`extensions/vscode/`, `ctxir-vscode`) featuring a live KV-cache status bar indicator, Activity Bar sidebar (`Telemetry & FinOps` + `Tenant Governance` TreeViews), OS Keychain `context.secrets` API key storage, side-by-side Markdown selection/file KV-cache inspector (`POST /ui/inspect`), one-click policy hot-reload (`POST /admin/policy/reload`), and local proxy launcher, verified via Node 24 unit tests + live `CtxirProxyServer` E2E test (`python/tests/test_phase34_vscode_extension.py`) and CI `security_audit`. Also authored `docs/PUBLISHING.md` covering PyPI Trusted Publishing, npm, crates.io, VS Code Marketplace, Open VSX, Homebrew, Scoop, Winget, Chocolatey, AUR, Snap, and Flatpak/Flathub.
- **Phase 35 (`ctxir-gate` Layer 2 Product + Trademark-Safe Ecosystem Blueprint, Done)**: Shipped the first Layer 2 product `ctxir-gate` (`python/ctxir/gate.py`, `ctxir gate` CLI subcommand, and reusable GitHub Action `actions/ctxir-gate/action.yml`) for PR-level KV-cache hit-ratio & USD regression gating with `--compare-healed` savings analysis and Markdown PR reports. Standardized the product roadmap onto trademark-safe `ctxir-*` names (`ctxir-gate`, `ctxir-flow`, `ctxir-desk`, `ctxir-pulse`, `ctxir-mesh`) in `docs/ECOSYSTEM_ARCHITECTURE.md` with multi-repo reference topology and quantitative viability study, and added `/internal/` to `.gitignore` to keep founder/commercial playbooks strictly out of the public repository.
- **Phase 36 (`v1.13.0` — `ctxir-flow` Prefix-Native Multi-Agent Orchestrator, Done)**: Shipped Layer 2 Product #2 `ctxir-flow` (`python/ctxir/flow.py`: `PrefixFlow`, `FlowAgent`, `FlowState`, `FlowStepRecord`, `FlowRunResult`) orchestrating sequential, conditionally branching, and tool-using specialist agents over a shared immutable root `ContextFrame` via `slice_for_subagent`. Verified root-prefix preservation mathematically via `root_frame.compare_prefix(step_frame).matched_blocks == len(root_frame)` (note: `stable_prefix_hash()` includes `Turn` blocks, so checking `compare_prefix` against `len(root_frame)` is the exact invariant for root immutability across handoffs) and direct composability with `evaluate_gate(result.frames)`. Bumped all workspace crates, PyPI/npm/VS Code manifests, Helm chart, and OpenAPI 3.1 to `v1.13.0`.
- **Phase 37 (Parallel DAG / Async `ctxir-flow` + OS Package Manager Manifests, Done)**: Extended `ctxir.flow` with `FlowParallelGroup` (concurrent thread-pool / `asyncio.gather` fan-out merging outputs and artifacts strictly in declared agent order to preserve KV-cache determinism for downstream synthesizer nodes) and `PrefixFlow.run_async(...)` (`async def` handlers + `async_execute_compiled`). Added `scripts/generate_manifests.py` and generated live `v1.13.0` SHA-256 verified manifests under `packaging/` for Homebrew (`ctxir.rb`), Scoop (`ctxir.json`), Winget (`arm00pv.ctxir.yaml`), AUR (`PKGBUILD`), and Flatpak AppStream (`ctxir-desk`).
- **Phase 38 (Live Homebrew/Scoop/Private Repos + TypeScript `PrefixFlow` + `ctxir-desk` Scaffold, Done)**: Published `arm00pv/homebrew-tap` (public), `arm00pv/scoop-bucket` (public), and `arm00pv/ctxir-internal` (verified private) via `gh`. Added zero-dependency `PrefixFlow` + `FlowParallelGroup` to `@ctxir/sdk` (`sdks/ts/src/flow.ts` + `sdks/ts/test/flow.test.ts`, wired into CI `security_audit` and live E2E tested against `CtxirProxyServer`). Scaffolded Layer 2 Product #3 `ctxir-desk` (`apps/ctxir-desk/`, Tauri v2 config with `externalBin` sidecar, zero-build in-memory-auth UI shell, and Flatpak builder manifest `io.github.arm00pv.CtxirDesk.yml`).
- **Phase 39 (`ctxir-pulse` Layer 3 Control Plane MVP + Automated Tap Publishing, Done)**: Built the zero-dependency SQLite-backed `ctxir-pulse` server (`python/ctxir/pulse.py`, `ctxir pulse` CLI, `CtxirPulseServer`, `PulseStore`, `PulseConfig`) ingesting live OTLP spans (`/ingest/otlp`, `/v1/traces`), HMAC-SHA256 verified webhooks (`/ingest/webhook`), and metadata-only audit JSONL (`/ingest/audit`), serving org-wide FinOps rollups (`/api/summary`), alerts (`/api/alerts`), centralized policy push + hot-reload (`POST /api/policies/push`), and a hardened `/ui` dashboard. Verified end-to-end closed-loop (`CtxirProxyServer` ⇄ `CtxirPulseServer`) in `test_phase39_pulse_and_tap_automation.py`. Added opt-in `publish_taps` job (`ENABLE_TAP_PUBLISH=true`, `TAP_GITHUB_TOKEN`) to `.github/workflows/release.yml` to auto-update `arm00pv/homebrew-tap` and `arm00pv/scoop-bucket` on every `v*` tag.
- **Phase 40 (`ctxir-pulse` Prometheus/Alert Routing + `ctxir-mesh` Distributed KV-Affinity Router, Done)**: Upgraded `ctxir-pulse` with `/metrics/prometheus`, rolling time-window queries (`?since_hours=`), and non-blocking outbound Slack/PagerDuty alert webhooks (`--alert-webhook-url`, `--alert-min-hit-ratio`). Shipped Layer 3 Product #2 `ctxir-mesh` (`python/ctxir/mesh.py`: `MeshClusterRouter`, `MeshNode`, `MeshRouteDecision`, `MeshScalingAdvice`) providing region-preferring, load-shedding BLAKE3 HRW KV-affinity routing, hot-prefix TTL tracking, KEDA/HPA autoscaling advice, and Prometheus metrics — completing working zero-dependency implementations for every single product block in `docs/ECOSYSTEM_ARCHITECTURE.md`!
- **Phase 41 (`v1.15.0` — Launch-Ready Showcase, Community Trust Docs & Private GTM Kit, Done)**: Added 1-command full-stack offline showcase (`examples/phase41_full_stack_showcase.py`), `SECURITY.md`, `CONTRIBUTING.md`, GitHub issue templates, and README badges/measured benchmark table; backed up the private Show HN / Reddit / design-partner outreach kit (`internal/LAUNCH_KIT.md`) to strictly private `arm00pv/ctxir-internal`; cut `v1.15.0` across all workspace crates, SDKs, Helm chart, OpenAPI, and Tauri/Flatpak manifests.
- **Phase 42 (Interactive GitHub Pages Landing & ROI Calculator Site, Done)**: Built a zero-dependency static landing page (`docs/site/index.html`) featuring live benchmark cards, an interactive KV-cache FinOps ROI calculator, 4-layer `ctxir-*` product explorer, and multi-channel install tabs, deployed automatically via `.github/workflows/pages.yml` to `https://arm00pv.github.io/ctxir/`.
- **Phase 43 (`ctxir-gate` v2 Multi-Suite/JUnit/Custom Pricing + Fuzz/Chaos Stress Hardening + Live Ollama Multi-Agent E2E, Done)**:
  - Upgraded `ctxir-gate` (`python/ctxir/gate.py` & `ctxir gate` CLI) with `ctxir-gate.json` multi-suite configs (`load_gate_suite_config`), directory auto-discovery (`discover_gate_suite_dir`), custom per-model USD pricing (`--input-per-million`, `--cached-per-million`), and native JUnit XML output (`to_junit_xml()`, `--junit-out`).
  - Hardened `PulseStore` SQLite with `timeout=30.0`, `PRAGMA journal_mode=WAL`, and `PRAGMA busy_timeout=5000`.
  - Added 16-thread Rust concurrency budget-race & live-reload stress test (`rust_proxy_concurrent_budget_cap_and_live_reload_race_safety` in `crates/ctxir-proxy/src/lib.rs`) + Python 60-trial adversarial fuzzing and 24-thread chaos suite (`test_phase43_hardening_chaos_and_gate_v2.py`) proving zero race-condition USD overspend, zero SQLite lock errors, deterministic BLAKE3 prefix hashes under tool/schema shuffling, and zero PII leakage.
  - Verified full 4-layer live multi-agent E2E (`examples/phase43_live_ollama_fullstack_benchmark.py`) against native Windows Ollama (`lfm3-omni:32k`): Step 0 (`planner`, cold `103.2s`, `0.0%` hit) → Step 1 (`reviewer`, `62.7s`, `95.5%` hit) → Step 2 (`approver`, `52.4s`, `91.9%` hit, `-49.2%` latency), with `root_preserved=True`, `gate_passed=True`, `pulse_otlp_events=3`, and `audit_lines=3`.
- **Phase 44 (`ctxir-mcp` Canonicalizer/Lockfile/JSON-RPC Interceptor + Real Native Rust Binary vs Python Parity E2E + Live 763B Cloud Verification, Done)**:
  - Shipped **`ctxir-mcp`** (`python/ctxir/mcp_hub.py`, `ctxir mcp pin|check` CLI): deterministically sorts tools and recursively sorts nested JSON Schema keys across MCP `tools/list`, OpenAI, and Anthropic payloads into identical BLAKE3 fingerprints matching `ctxir-core`'s `ToolSet`, pins inventories to `ctxir-mcp.lock.json` (`McpSchemaRegistry`), pinpoints exact added/removed/modified tools (`McpDriftReport`), and provides a drop-in JSON-RPC 2.0 `tools/list` interceptor (`McpJsonRpcInterceptor`) with strict lock enforcement (JSON-RPC error `-32001`).
  - Added **Real Compiled Native Rust `ctxir-proxy` Binary vs Python `CtxirProxyServer` Black-Box Parity Suite** (`python/tests/test_phase44_mcp_and_rust_parity.py`): compiles and spawns the actual `ctxir-proxy` OS binary alongside Python `CtxirProxyServer` against a shared stub LLM upstream and live `CtxirPulseServer`, asserting bit-for-bit parity on `X-Ctxir-Auto-Healed`, `X-Ctxir-Affinity-Key`, `X-Ctxir-Stable-Prefix-Hash`, `X-Ctxir-Est-Cost-Usd`, `X-Ctxir-Sim-Cache-Hit`, `403` model allowlist enforcement, live `POST /admin/policy/reload`, verified HMAC-SHA256 webhook + OTLP span ingestion into `CtxirPulseServer`, and zero-PII/zero-key-leakage JSONL audit logs (`["allowed", "allowed", "policy_denied", "policy_reloaded", "allowed"]`). Also caught two real bugs during parity testing: (1) space- and hyphen-separated volatile headers like `Request ID:` / `request-id:` / `Session ID:` were previously missed by both `ctxir-core`'s `find_volatile_marker` and `python/ctxir/adapters.py`'s `_VOLATILE_LINE_RE` — now uniformly healed across Rust and Python; (2) `_resolve_rust_proxy_binary()` must run `cargo build -p ctxir-proxy` whenever `cargo` is available so it never tests a stale `target/debug/ctxir-proxy` binary left from an earlier phase.
  - Verified full 4-layer live multi-agent E2E on a real **763B cloud model** (`deepseek-v4.1-flash:1214-cloud` via `http://127.0.0.1:11434`): Step 0 (`planner`, cold `1,100ms`, `0.0%` hit) → Step 1 (`reviewer`, `524ms`, `96.1%` hit) → Step 2 (`approver`, `543ms`, `93.6%` hit) — **-51.5% average warm latency reduction**, `root_preserved=True`, `gate_passed=True`, `pulse_otlp_events=3`, `audit_lines=3` (noting that `deepseek-v4.1-flash:1214-cloud` is a reasoning model whose `reasoning_content` can consume tight `max_tokens<=32` budgets on short steps).
- **Phase 45 (Live `ctxir-mcp` Stdio/HTTP Proxy + Native Rust `ctxir-cli mcp` + SSE/Failover/Load Parity + `ctxir-desk` Harness + Universal Agent Harness & Ollama Compatibility Fixes, Done)**:
  - Upgraded `ctxir-mcp` (`python/ctxir/mcp_hub.py`, `python/ctxir/cli.py`) with live transparent MCP JSON-RPC 2.0 bridges: `run_mcp_stdio_proxy` (`ctxir mcp proxy --lock ... --auto-pin|--strict-lock -- <cmd>`) for Claude Desktop/Cursor/Windsurf and `McpHttpProxyServer` (`ctxir mcp proxy --upstream ...`) for Streamable HTTP MCP servers.
  - Implemented native Rust `ctxir-cli mcp pin|check` (`crates/ctxir-cli/src/main.rs`) producing bit-for-bit identical `ctxir-mcp.lock.json` files and BLAKE3 fingerprints cross-verified bidirectionally against Python `ctxir mcp`.
  - Audited and fixed **five universal agent harness & Ollama compatibility bugs** affecting `dsh`, Cline, Aider, OpenCode, Goose, Roo, Codex CLI, and native Ollama clients across BOTH Rust (`crates/ctxir-proxy/src/lib.rs`) and Python (`python/ctxir/proxy.py`, `python/ctxir/adapters.py`):
    1. **Lossless Multi-Turn Message Healing**: stopped destructively overwriting `messages` with text-only compiled turns; non-leading-system messages now preserve `assistant.tool_calls`, `content: null`, `reasoning_content`, `thinking`, Ollama `images`, OpenAI multimodal arrays, and Anthropic `tool_use`/`tool_result` blocks 100% verbatim while surgically healing leading system prompts and canonicalizing `tools` (preserving extra fields like `function.strict`).
    2. **Native Ollama `/api/chat` & `application/x-ndjson` Streaming**: added `/api/chat` (`ollama` protocol, never injecting OpenAI-only `prompt_cache_key`) and live line-by-line streaming for `application/x-ndjson` / `application/ndjson` in both proxies.
    3. **Inbound `Transfer-Encoding: chunked` Decoding in Python `CtxirProxyServer`**: decoded chunked POST bodies from Go `net/http` / Rust `reqwest` / Node `undici` harnesses (previously read 0 bytes).
    4. **`Expect: 100-continue` Immediate Handshake in Rust `ctxir-proxy`**: replies `HTTP/1.1 100 Continue\r\n\r\n` before reading bodies and strips `expect` as hop-by-hop.
    5. **Duplicate Tool Deduplication**: deduplicated overlapping tool names cleanly instead of raising HTTP 422 `DuplicateToolName`.
  - Fixed two live bugs caught in `apps/ctxir-desk/ui/app.js` by the new `ctxir-desk` live integration harness (`metrics.avg_simulated_cache_hit_ratio` / `metrics.requests_total` field names and `POST /ui/inspect` `"body"` key).
  - Verified live against native Windows Ollama (`127.0.0.1:11434`) through the compiled Rust `ctxir-proxy.exe` binary: `GET /api/tags` (22 models), `POST /api/chat` (`200`, `application/x-ndjson`, `healed=true`, 8 chunks in `594ms`), and multi-turn `POST /v1/chat/completions` with `assistant.tool_calls` + `role: "tool"` (`200`, `healed=true`).
- **Phase 46 (`ctxir doctor` Preflight CLI + Native Rust HTTP/1.1 Keep-Alive Reuse + Sanitized `--debug-requests` + 5-Harness Compatibility Matrix, Done)**:
  - Shipped **`ctxir doctor`** (`python/ctxir/doctor.py`, `ctxir doctor` CLI): zero-dependency preflight diagnostics probing IPv4 vs IPv6/WSL2 `localhost` traps, upstream `/api/tags` & `/v1/models` reachability + model discovery, live `ctxir-proxy` `/health` & `/ui/inspect` auto-healing, lossless multi-turn `tool_calls` verification, and ready-to-copy harness env vars (`OPENAI_BASE_URL`, `OLLAMA_HOST`, `ANTHROPIC_BASE_URL`). Verified live against native Windows Ollama (`127.0.0.1:11434`, 22 models discovered, `HEALTHY`).
  - Added **RFC 9112 HTTP/1.1 Keep-Alive connection reuse** (up to 128 requests per persistent socket, 5s idle timeout, buffered `BufReader` reuse + trailing chunked-body CRLF consumption) in native Rust `crates/ctxir-proxy/src/lib.rs`, preventing connection-pool churn and `EOF` retries for Go `net/http` (`dsh`), Rust `reqwest`, Node `undici`, and Python `httpx` harnesses (note: streaming SSE/NDJSON and error paths cleanly emit `Connection: close`, and unit-test `http_request` uses TCP write half-close so all tests stay sub-second).
  - Added strictly metadata-only **`--debug-requests` / `CTXIR_DEBUG_REQUESTS=1`** live stderr diagnostics across BOTH Rust `ctxir-proxy` and Python `CtxirProxyServer` (`[ctxir-debug] <method> <path> proto=... status=... model=... healed=... volatile=... stream=... ms=...`), verified to leak zero prompt PII and zero API keys.
  - Added **5-Harness Compatibility Matrix** (`python/tests/test_phase46_doctor_keepalive_and_harness_matrix.py`) proving Rust-vs-Python parity across `dsh`/Ollama (`/api/show`, `/api/chat`), Cline/Roo (`developer` role, `stream_options`, `tool_choice`, multimodal `image_url`), Claude Code (`system` block arrays, `thinking`, `tool_use`/`tool_result`), Aider/vLLM/OpenRouter (`top_k`, `repetition_penalty`, `provider`), and Codex CLI (`/v1/responses` + `function_call_output`).
  - **Live `dsh` Feedback Fixes (OpenAPI Version + Real Upstream-Reported Cache Metrics)**:
    - Fixed `python/ctxir/openapi.py` wheel fallback (previously hardcoded `"version": "1.6.0"` when installed from PyPI without repo `docs/openapi.json`) to dynamically stamp live `ctxir.__version__` and include `/api/chat` + `/admin/*` paths; also stamped `info.version = env!("CARGO_PKG_VERSION")` in Rust `ctxir-proxy` and live `__version__` in `python/ctxir/telemetry.py`.
    - Added **real upstream-reported token & KV-cache hit tracking** across BOTH Rust `ctxir-proxy` and Python `CtxirProxyServer` (parsing OpenAI/Ollama `usage.prompt_tokens_details.cached_tokens`, DeepSeek `usage.prompt_cache_hit_tokens`, Anthropic `usage.cache_read_input_tokens`, OpenAI Responses `usage.input_tokens_details.cached_tokens`, and native Ollama `/api/chat` `prompt_eval_count` from both buffered JSON and live SSE/NDJSON streams), exposed in `GET /metrics` (`upstream_usage_responses`, `upstream_prompt_tokens_total`, `upstream_cached_tokens_total`, `real_upstream_cache_hit_ratio` — `null` when unreported) and Prometheus alongside `avg_simulated_cache_hit_ratio`.
- **Phase 47 (`v1.16.0` Release — Real Upstream USD Reconciliation, Real-vs-Sim Dashboard/VS Code/Desk UIs & Live Ollama Harness Verifier, Done)**:
  - Added real upstream USD cost & KV-cache savings reconciliation (`real_upstream_cost_usd_today`, `real_upstream_savings_usd_today` in `/metrics`, `/metrics/prometheus`, OpenAPI 3.1, and `@ctxir/sdk`) using active pricing profiles + per-model `model_pricing` policy overrides across BOTH Rust `ctxir-proxy` and Python `CtxirProxyServer`.
  - Updated `/ui` (`python/ctxir/ui.py` & `crates/ctxir-proxy/src/dashboard.html`), `ctxir-desk` (`apps/ctxir-desk/ui/app.js`), and `ctxir-vscode` (`extensions/vscode/src/proxyService.ts`) to clearly distinguish **Real Upstream KV-Cache Hit %** from **Simulated KV-Cache Hit %**.
  - Added 1-command live harness verifier (`examples/verify_ollama_harness.py`) and bumped all 10 workspace manifests + `CHANGELOG.md` to `v1.16.0` for multi-registry publishing (PyPI, npm `@ctxir/sdk`, crates.io, GHCR, Helm OCI, Homebrew/Scoop taps).
- **Phase 48 (Real Upstream Response Headers + Full OTLP FinOps Propagation into `ctxir-pulse` + Live Homebrew/Scoop `v1.16.0` Sync, Done)**:
  - Emitted CORS-exposed `X-Ctxir-Upstream-Prompt-Tokens` and `X-Ctxir-Upstream-Cached-Tokens` HTTP response headers across BOTH Rust `ctxir-proxy` and Python `CtxirProxyServer` (parsed into `CtxirResponseMeta.upstreamPromptTokens` / `.upstreamCachedTokens` in `@ctxir/sdk`).
  - Closed the end-to-end OTLP FinOps gap between `ctxir-proxy` and `ctxir-pulse`: attached `ctxir.tenant`, `ctxir.input_tokens`, `ctxir.est_cost_usd`, `ctxir.est_savings_usd`, and real upstream attributes (`ctxir.upstream_prompt_tokens`, `ctxir.upstream_cached_tokens`, `ctxir.real_upstream_cost_usd`, `ctxir.real_upstream_savings_usd`) to every OTLP span, and upgraded `PulseStore` (`python/ctxir/pulse.py` with automatic SQLite `ALTER TABLE` migration, `ctxir.sim_cache_hit_ratio` support, `/api/summary`, and `/metrics/prometheus`) to aggregate fleet-wide real upstream hit ratio & reconciled USD cost/savings across Rust and Python proxy clusters.
  - Regenerated SHA-256 verified `v1.16.0` `packaging/` manifests (`Homebrew`, `Scoop`, `Winget`, `AUR`) and synced live `arm00pv/homebrew-tap` (`fb88940`) and `arm00pv/scoop-bucket` (`2c5b1de`).
- **Phase 49 (Active Prefix Intelligence: Zero-Regex `PrefixDiffHealer` + Epoch-Pinned Tool-Output Compaction + `--inject-stream-usage` / Real TTFT + `ctxir-pulse` Real-Upstream Alerting + Live Head-to-Head Ollama Benchmark, Done)**:
  - **Root-Cause Analysis of `dsh` Single-Session Ollama Evaluation**:
    - On a single-session, clean-prompt `dsh` harness talking directly to local Ollama, `llama.cpp` already reuses its single-slot KV prefix natively whenever the system prompt is static and context fits inside `num_ctx`. Passive regex-only healing therefore yields ~0% delta on already-clean single sessions.
    - Where `ctxir` becomes genuinely **game-changing** over raw Ollama (and cloud APIs) is **active context optimization**:
      1. **Zero-Regex Stateful `PrefixDiffHealer`** (`python/ctxir/prefix_healer.py` & `crates/ctxir-proxy/src/lib.rs`, enabled by default, opt-out via `--no-auto-diff-heal` / `CTXIR_NO_AUTO_DIFF_HEAL=1`): tracks up to 64 LRU system-prompt templates (`>= 70%` Jaccard/positional line overlap), automatically discovers *any* mutating lines (`Harness step 3 of 10`, `Dirty workspace files: ...`, `Remaining tool budget: ...`, non-ISO dates) without brittle regex rules, and relocates them to the trailing `[ephemeral id=auto-extracted-ephemeral]` turn (exposing `X-Ctxir-Diff-Healed-Lines` + `diff_healed_lines_total`).
      2. **Epoch-Pinned Prefix-Safe Tool-Output Compaction** (`compact_tool_outputs_checkpoint`, opt-in via `--compact-tool-chars <N>` / `CTXIR_COMPACT_TOOL_CHARS=<N>`): deterministically compacts oversized stale `role: "tool"` outputs older than `keep_recent=4` ONLY at `epoch_step=4` checkpoint boundaries (`frontier = ((len - 4) // 4) * 4`) using deterministic head/tail + SHA-256 digest markers (`[ctxir:compacted ... sha=...]`), keeping the prefix 100% byte-identical between checkpoints while slashing token bloat and avoiding Ollama's `num_ctx` sliding-window KV eviction cliff (exposing `X-Ctxir-Compacted-Tools`, `compacted_tool_outputs_total`, `compacted_chars_saved_total`).
      3. **Opt-In `--inject-stream-usage` (`CTXIR_INJECT_STREAM_USAGE=1`) & Real Measured TTFT (`avg_ttft_ms`)**: automatically injects `stream_options: {"include_usage": true}` on streaming OpenAI requests when absent so real upstream `cached_tokens` are captured even on SSE streams, and measures real upstream Time-To-First-Token (`avg_ttft_ms` in `/metrics` & Prometheus `ctxir_proxy_avg_ttft_ms`).
      4. **`ctxir-pulse` Real-Upstream UI & Alert Routing** (`python/ctxir/pulse.py`): `/ui` displays reconciled `(real)` vs `(sim)` hit ratio & USD spend/savings, and `--alert-min-hit-ratio` triggers outbound alerts on degraded `real_upstream_hit_ratio` during `/ingest/otlp` ingestion even when simulated hit ratio looks optimistic.
  - **Live Head-to-Head Ollama Benchmark (`examples/phase49_ollama_gamechanger_benchmark.py`, native Windows Ollama `127.0.0.1:11434`, `lfm3:latest` 1.7B Q4_K_M on CPU `llamacpp`, compiled Rust `ctxir-proxy` binary)**:
    - **Scenario A — Zero-Regex Dynamic System-Prompt Healing (`PrefixDiffHealer`, 4 turns, ~2,050-token system prompt with 3 non-regex mutating lines at top)**:
      - Direct Ollama warm Turns 3–4 prefill: **`52,782.8 ms`** (`12.4s` + `40.4s`).
      - Rust `ctxir-proxy` (`PrefixDiffHealer`, `diff_healed_lines=3` on Turns 2–4) warm Turns 3–4 prefill: **`23,067.3 ms`** (`11.6s` + `11.5s`, Turn 4 alone **3.51x faster**!) -> **`2.29x` faster prefill (`-56.3%` prefill time)** with zero regexes and zero harness changes.
    - **Scenario B — Epoch-Pinned Tool-Output Compaction (`--compact-tool-chars 400`, 3 turns over a 9–13 message session with a 6KB verbose build log in `role: "tool"`)**:
      - Direct Ollama all 3 turns: **`7,871` prompt tokens** (`2,599` + `2,624` + `2,648`), **`58,452.1 ms`** total prefill (Turn 1 cold: `49,484.4 ms` / `72.5s` wall).
      - Rust `ctxir-proxy --compact-tool-chars 400` all 3 turns: **`983` prompt tokens** (`303` + `328` + `352`), **`16,306.3 ms`** total prefill (Turn 1: `7,666.1 ms` = **`6.45x` faster Turn 1 prefill**; Turns 2–3 stayed warm KV hits at `4.4s`/`4.2s`) -> **`87.5%` fewer prompt tokens** and **`3.58x` faster total prefill**!
    - **Live Ollama Cloud Model Benchmark (`deepseek-v4.1-flash:1214-cloud` 763B via `127.0.0.1:11434`, compiled Rust `ctxir-proxy` binary)**:
      - **Scenario A (`PrefixDiffHealer`, 4,031-token dynamic system prompt, `diff_healed_lines=3`)**: Direct Ollama Cloud warm Turns 3–4 avg wall latency **`578.3 ms`** (`584.5 ms` + `572.1 ms`) vs Rust `ctxir-proxy` **`475.9 ms`** (`491.8 ms` + `459.9 ms`) -> **`-17.7%` end-to-end cloud wall latency** (plus 50–90% cached-prefix billing discount on paid APIs).
      - **Scenario B (`--compact-tool-chars 400`, 3 turns over 9–13 message tool session)**: Direct Ollama Cloud **`7,527` prompt tokens** (`2,494` + `2,509` + `2,524`) vs Rust `ctxir-proxy` **`903` prompt tokens** (`286` + `301` + `316`) -> **`-88.0%` fewer billed cloud prompt tokens**!
    - **Ollama Telemetry Note**: Modern Ollama `llamacpp` `/api/chat` reports `prompt_eval_count` as total prompt length (including KV-cached prefix tokens), whereas `prompt_eval_duration` (ns) directly reflects real hardware prefill compute time for local models (and `wall_ms` for remote `:cloud` models where Ollama omits `prompt_eval_duration`).
- **Phase 50 (`v1.17.0` Release — Sticky `--compact-above-tokens` `num_ctx` Watermark Guard + `--prefix-affinity-queue` Single-Slot Prefix Coalescing Scheduler + Live Multi-Agent Ollama Proof, Done)**:
  - **Sticky Raw-Input Watermark Guard (`--compact-above-tokens <N>` / `CTXIR_COMPACT_ABOVE_TOKENS=<N>`)**: evaluates `estimate_messages_tokens(raw_msgs) > compact_above_tokens` against the **uncompacted** incoming messages (`raw_msgs`) across both Rust `ctxir-proxy` and Python `CtxirProxyServer`. Short sessions below the watermark remain 100% verbatim; once a growing session crosses the watermark, compaction activates monotonically (defaulting `compact_tool_chars=600` if unset) and NEVER un-compacts on subsequent turns, preventing KV-cache thrashing and Ollama `num_ctx` sliding-window evictions.
  - **Prefix-Affinity Request Queue Scheduler (`--prefix-affinity-queue` / `CTXIR_PREFIX_AFFINITY_QUEUE=1`)**: zero-dependency `Condvar` + `VecDeque` (`PrefixAffinityScheduler`, RAII `Drop` guard in Rust / `try..finally` in Python) that dispatches queued concurrent LLM waiters matching `last_affinity_key` ahead of different-prefix waiters (with anti-starvation cap `max_streak=4`), emitting `X-Ctxir-Queue-Reordered: true` and `prefix_queue_reordered_total` (`ctxir_proxy_prefix_queue_reordered_total`).
  - **Live Multi-Agent Ollama Verification (`examples/phase50_prefix_queue_and_watermark_benchmark.py`, `lfm3:latest` 1.7B Q4_K_M on CPU `llamacpp`, compiled Rust `ctxir-proxy` binary)**:
    - Interleaved concurrent 2-agent fleet (`A1, B1, A2, B2` with distinct ~1,150-token prefixes):
      - Direct Ollama FIFO order `['A1', 'B1', 'A2', 'B2']`: total prefill **`66,606.6 ms`**, Agent-Alpha (`A1`+`A2`) finished at **`74,363.7 ms`**.
      - Rust `ctxir-proxy --prefix-affinity-queue` coalesced order **`['A1', 'A2', 'B1', 'B2']`** (`prefix_queue_reordered_total=1`, `A2` marked `X-Ctxir-Queue-Reordered: true`): total prefill **`45,104.7 ms`** (**`-32.3%` less prefill compute / `1.48x` faster prefill**), Agent-Alpha (`A1`+`A2`) finished at **`45,694.6 ms`** (**`-38.5%` faster**). Note: opt-in specifically for single-slot/VRAM-constrained runners (`OLLAMA_NUM_PARALLEL=1`), since serializing to 1 slot trades off minor decode overlap on multi-parallel servers (`95.3s` vs `84.1s` total wall across all 4 jobs).
  - Bumped all workspace manifests (`Cargo.toml`, `crates/*`, `pyproject.toml`, `python/ctxir/__init__.py`, `sdks/ts/package.json`, `extensions/vscode/package.json`, `apps/ctxir-desk/*`, `charts/ctxir-proxy/*`, `deploy/*`, `docs/openapi.json`, `crates/ctxir-proxy/src/openapi.json`, `CHANGELOG.md`) to **`v1.17.0`**.
- **Phase 51 (Universal Multi-Protocol Active Prefix Intelligence: Anthropic `/v1/messages` `tool_result` & OpenAI `/v1/responses` `function_call_output` Parity + `/ui`, `ctxir-desk`, and `@ctxir/sdk` Live Telemetry Cards, Done)**:
  - Extended `compact_tool_outputs_checkpoint`, `estimate_messages_tokens`, sticky `--compact-above-tokens` watermark gating, and zero-regex `PrefixDiffHealer` across BOTH Rust (`crates/ctxir-proxy/src/lib.rs`) and Python (`python/ctxir/prefix_healer.py`, `python/ctxir/proxy.py`) to cover ALL FOUR supported proxy protocols:
    - **Anthropic `/v1/messages`**: auto-heals non-regex dynamic lines inside `system` (keeping `cache_control: ephemeral` breakpoints byte-identical across turns) and deterministically compacts stale oversized `tool_result` blocks (both string `content` and `[{"type": "text", "text": ...}]` block arrays) while preserving `tool_use_id`, `is_error`, and structured `tool_use` / `thinking` blocks verbatim.
    - **OpenAI `/v1/responses`**: auto-heals non-regex dynamic lines inside `instructions`, preserves structured `function_call` / `function_call_output` arrays losslessly, and compacts stale oversized `function_call_output.output` strings at 4-item epoch checkpoints.
  - Surfaced live Phase 49–50 Active Prefix Intelligence telemetry (`diff_healed_lines_total`, `compacted_tool_outputs_total`, `avg_ttft_ms`, `prefix_queue_reordered_total`) across `/ui` (`python/ctxir/ui.py` & `crates/ctxir-proxy/src/dashboard.html`), `ctxir-desk` (`apps/ctxir-desk/ui/index.html` & `app.js`), and `@ctxir/sdk` (`sdks/ts/src/types.ts` & `client.ts`: `diffHealedLines`, `compactedTools`, `queueReordered`).
  - Added Rust-vs-Python parity suite (`python/tests/test_phase51_anthropic_responses_compaction_and_ui.py`).
- **Design Invariants Noted in Phases 28–35**:
  - Represent `TenantPolicy.allowed_models` as `Option<Vec<String>>` (Rust) / `list[str] | None` (Python) so an enterprise tenant specifying `"allowed_models": []` explicitly overrides a restricted `default.allowed_models` back to unrestricted, whereas omitting the field inherits `default`.
  - Include CORS response headers on `401`, `403`, and `429` error responses so browser and IDE extensions can inspect structured error JSON (`error`, `model`, `allowed_models`, `retry_after_seconds`) without opaque CORS failures.
  - Compare raw policy file bytes (not filesystem `mtime` alone) in the policy watch thread so fast updates and Kubernetes ConfigMap `..data` symlink flips never miss a reload due to 1-second timestamp granularity, while updating `last_bytes` on change so malformed files log a single reload error instead of spamming every interval.
  - Never persist the `/ui` admin `X-Ctxir-Api-Key` input to `localStorage`/`sessionStorage`; keep it strictly in DOM memory and never echo `proxy_api_key`, `webhook_secret`, or `otlp_headers` from `/admin/policy`, `/admin/tenants`, `/health`, or `/metrics`. In `extensions/vscode`, store the proxy API key only in VS Code `context.secrets` (OS Keychain), never in `settings.json`.
  - Check both daily token quota AND daily USD spend cap atomically inside `try_consume_usage` before mutating either map so a USD budget rejection never consumes a tenant's token quota (and vice versa).
  - Keep `extensions/vscode/package.json` CommonJS (no `"type": "module"`) for VS Code extension host compatibility and zero runtime `dependencies` (only `devDependencies` for `typescript`, `@types/vscode`, `@vscode/vsce`); isolate pure HTTP/formatting logic in `src/proxyService.ts` so `node --test` and Python E2E tests run without VS Code UI host or npm install in CI.
  - Always keep explicit `version = "<x.y.z>"` alongside `path = "../ctxir-core"` in `crates/ctxir-cli/Cargo.toml` and `crates/ctxir-proxy/Cargo.toml` (otherwise `cargo publish` rejects path-only internal deps) and include `LICENSE` inside both `extensions/vscode/` and `sdks/ts/` so `vsce package` and `npm publish` emit zero warnings.
- **Next Milestones**:
  - **Public Registry Publishing (`PyPI`, `npm` `@ctxir/sdk`, `crates.io`, `VS Code Marketplace` / `Open VSX`, `Homebrew` / `Winget` / `Scoop`)**: Pre-wired in `.github/workflows/release.yml` behind opt-in repo variables (`ENABLE_*_PUBLISH`) + `SHA256SUMS.txt` on every `v*` GitHub Release ([docs/PUBLISHING.md](PUBLISHING.md)).
  - **Product Suite ([docs/ECOSYSTEM_ARCHITECTURE.md](ECOSYSTEM_ARCHITECTURE.md))**: Build downstream open-source + commercial products on top of `ctxir-core` / `ctxir-proxy` using trademark-safe `ctxir-*` naming: `ctxir-gate` (PR cache/cost CI bot — shipped!), `ctxir-flow` (prefix-native multi-agent runtime), `ctxir-desk` (Tauri desktop app for Flathub/Win/Mac + VS Code/browser extensions), `ctxir-pulse` (observability, FinOps & policy control plane), and `ctxir-mesh` (distributed KV-affinity router).
