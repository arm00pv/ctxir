# `ctxir` Product Ecosystem Architecture ("The Pydantic Moment")

> **Strategic Thesis**: Just as Pydantic turned a high-performance Rust core (`pydantic-core`) and ubiquitous Python library (`pydantic`) into a full developer platform (**Pydantic AI**, **Pydantic Evals**, **Pydantic Logfire**), `ctxir` is engineered as the **deterministic Rust Context-IR & KV-cache foundation** for a family of open-source developer tools and commercial FinOps/Governance products.

---

## 1. Layered Product Ecosystem Architecture

```mermaid
flowchart TB
    subgraph L3["Layer 3: Commercial Cloud & Enterprise Platform (The Logfire Moment)"]
        direction LR
        FLAME["ctxir Flame (Observability & FinOps Cloud)<br/>KV-Cache Heatmaps, USD Attribution, Anomaly Alerts"]
        CTRL["ctxir Control Plane (Enterprise Governance)<br/>Signed Policy Distribution, SSO/RBAC, SOC2 Audit Vault"]
        FLEET["ctxir Fleet Router (HA Multi-Region)<br/>Cluster-Wide Prefix Index & GPU Autoscaling"]
    end

    subgraph L2["Layer 2: High-Value Open-Source Product Suite (The Pydantic AI & Evals Moment)"]
        direction LR
        AGENTS["ctxir-agents<br/>Prefix-Native Multi-Agent Framework<br/>Zero-Bust Subagent Forking & Adaptive Tiers"]
        EVALS["ctxir-evals<br/>Cache-Aware Eval & CI Regression Gate<br/>Accuracy + Cache-Hit % + USD Diff Checks"]
        STUDIO["ctxir Studio (Desktop & IDE Suite)<br/>VS Code/Cursor Ext + Tauri Desktop App (Flathub)<br/>Prompt Flamegraphs & Local FinOps"]
        MCP["ctxir-mcp-hub<br/>Deterministic MCP Tool Registry & Schema Stabilizer"]
    end

    subgraph L1["Layer 1: Universal SDKs, Adapters & Edge Gateway (Built Today — v1.12.0+)"]
        direction LR
        PY["ctxir Python SDK (PyO3 ABI3)<br/>wrap_openai, wrap_anthropic, LangChain, Agents"]
        TS["@ctxir/sdk (Zero-Dep TypeScript)<br/>createCtxirFetch, SSE, WebCrypto HMAC"]
        PROXY["ctxir-proxy (Rust / Python Gateway)<br/>Multi-Tenant Quotas, USD Caps, Hot-Reload, /ui"]
        CLI["ctxir CLI & VS Code Extension<br/>Lint, Diff, Sim, Compile, Status Bar & TreeViews"]
    end

    subgraph L0["Layer 0: Zero-Bloat Rust Engine (ctxir-core — Built Today)"]
        CORE["ctxir-core (4 Crates: blake3, serde, serde_json, thiserror)<br/>5-Stratum Merkle Prefix IR | Deterministic Compilers | BPE Tokenizer<br/>PrefixCacheSimulator | HRW Affinity Router | FIPS HMAC-SHA256"]
    end

    subgraph UP["Upstream LLM & Inference Providers"]
        direction LR
        CLOUD["OpenAI / Anthropic / Gemini / DeepSeek / Bedrock / OpenRouter"]
        LOCAL["vLLM / SGLang / Ollama / llama.cpp Clusters"]
    end

    L3 --> L2
    L3 --> L1
    L2 --> L1
    L1 --> CORE
    PROXY --> CLOUD
    PROXY --> LOCAL
    PY --> CLOUD
    PY --> LOCAL
```

---

## 2. Live Runtime Data Plane vs. Telemetry & Control Plane

How all future products plug into `ctxir` without adding latency to the LLM hot path:

```mermaid
flowchart LR
    subgraph DEV["Developer & App Surfaces"]
        APP["AI App / ctxir-agents"]
        IDE["VS Code / Cursor / ctxir Studio"]
        CI["GitHub Actions / ctxir-evals"]
    end

    subgraph DATA["Hot Data Plane (Sub-Millisecond Rust)"]
        GW["ctxir-proxy Edge Sidecar<br/>Auto-Heal + Canonicalize + HRW Route<br/>Atomic Token & USD Budget Guard"]
        LLM["Upstream LLM / vLLM Fleet"]
    end

    subgraph TELEM["Async Telemetry & Control Plane (Zero Hot-Path Blocking)"]
        OTLP["OTLP Traces & Prometheus Metrics"]
        HOOK["Signed HMAC-SHA256 Webhooks"]
        AUDIT["Sanitized JSONL Audit Log (Zero PII)"]
        POL["Policy & Pricing Bundle Distributor"]
        FLAME2["ctxir Flame / Enterprise Console"]
    end

    APP -->|"OpenAI / Anthropic / Gemini Wire API"| GW
    IDE -->|"/ui/inspect, /metrics, /admin/*"| GW
    CI -->|"Prefix Diff + Cache Sim + Budget Gate"| GW
    GW -->|"Prefix-Pinned Request"| LLM

    GW -.->|"Non-blocking export"| OTLP
    GW -.->|"Budget / Quota / Failover"| HOOK
    GW -.->|"Metadata-only compliance"| AUDIT
    OTLP --> FLAME2
    HOOK --> FLAME2
    AUDIT --> FLAME2
    FLAME2 -->|"Signed policy.json"| POL
    POL -->|"POST /admin/policy/reload"| GW
```

---

## 3. Product Suite Blueprint & Build Order

| Priority | Project | Analogy in Pydantic Ecosystem | Core `ctxir` Capabilities It Builds On | Distribution / License |
| --- | --- | --- | --- | --- |
| **Now (Done)** | **`ctxir` + `ctxir-proxy` + `@ctxir/sdk` + `ctxir-vscode`** | `pydantic-core` + `pydantic` | `ContextFrame`, 5-stratum Merkle hashes, auto-heal proxy, FinOps, policy tiers, audit log | Apache-2.0 (PyPI, npm, crates.io, GHCR, Helm, VS Code/Open VSX) |
| **Next #1** | **`ctxir-evals`** (Prompt & Cache-Hit Regression CI) | `pydantic-evals` | `PrefixCacheSimulator`, `diff_frames`, `lint_frame`, custom `model_pricing`, GitHub Action PR bot | Apache-2.0 CLI/Action + Pro Dashboard |
| **Next #2** | **`ctxir-agents`** (Prefix-Native Agent Framework) | `pydantic-ai` | `fork_subagent`, `slice_for_subagent`, `AdaptiveSession`, MCP canonicalizer, tool loop, OTLP | Apache-2.0 (Python + TypeScript) |
| **Next #3** | **`ctxir Flame`** (Observability, FinOps & Policy Control Plane) | **Pydantic Logfire** | OTLP exporter, Prometheus gauges, `X-Ctxir-Est-Savings-Usd`, HMAC webhooks, `--audit-log`, `/admin/policy/reload` | Open-Core SaaS + Self-Hosted Enterprise |
| **Next #4** | **`ctxir Studio`** (Desktop App + Browser Extension) | Developer Workbench | Embedded `ctxir-proxy` + `/ui` web app wrapped in Tauri (native GUI) + Chrome/Firefox DevTools panel | Apache-2.0 / Freemium (**Flathub**, Homebrew Cask, Winget, Chrome Web Store) |
| **Next #5** | **`ctxir-fleet`** (Distributed KV-Aware Router) | Enterprise Gateway | HRW `rank_replicas`, active health probing, shared cluster prefix-affinity map for vLLM/SGLang | Enterprise / Kubernetes Operator |

---

## 4. Phased Product Rollout Roadmap

```mermaid
flowchart LR
    P1["Phase A: Distribution<br/>Publish PyPI, npm, crates.io,<br/>VS Code Marketplace, Open VSX,<br/>Homebrew & Scoop"]
    P2["Phase B: Developer Pull<br/>Launch ctxir-evals GitHub Action<br/>(PR Cache-Hit & USD Diff Bot)<br/>+ ctxir-agents SDK"]
    P3["Phase C: Visual Workbench<br/>Launch ctxir Studio (Tauri Desktop<br/>for Flathub/Win/Mac) + Browser<br/>LLM Cache Inspector"]
    P4["Phase D: Commercial Engine<br/>Launch ctxir Flame Cloud<br/>(Multi-Cluster FinOps, Policy<br/>Control Plane, SOC2 Audit Vault)"]

    P1 --> P2 --> P3 --> P4
```

---

## 5. Why This Defensible Moat Works

1. **Zero-Friction Bottom-Up Wedge**: Developers adopt `ctxir-proxy`, `ctxir-vscode`, or `ctxir-evals` in 2 minutes with zero code rewrites and see immediate 40%–90% prompt cost reductions.
2. **Shared Rust Invariants Everywhere**: Every downstream product imports `ctxir-core` (via PyO3, native binary, or HTTP/OpenAPI) — guaranteeing identical BLAKE3 prefix hashes, BPE token counts, and USD attribution across IDE, CI, runtime proxy, and cloud dashboards.
3. **Privacy-First Enterprise Adoption**: Because `ctxir` already enforces metadata-only audit logging (`--audit-log`), in-memory secrets, and zero prompt leakage, `ctxir Flame` can deliver full FinOps & governance visibility to regulated enterprises without ever storing raw customer prompts.
