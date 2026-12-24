# `ctxir` Product Ecosystem Architecture & Viability Study

> **Strategic Thesis**: `ctxir` follows the proven **Rust-Core → Universal SDK/Proxy → Open-Source Developer Suite → Commercial Control Plane** open-core playbook. Every downstream product uses `ctxir`'s zero-bloat Rust Context-IR (`ctxir-core`) as its shared source of truth for deterministic prefix hashing, BPE token counting, and FinOps cost attribution — using original, cohesive `ctxir-*` product names with zero third-party brand overlap.

---

## 1. Layered Product Ecosystem Architecture (Trademark-Safe `ctxir-*` Suite)

```mermaid
flowchart TB
    subgraph L3["Layer 3: Commercial Cloud & Enterprise Platform"]
        direction LR
        PULSE["ctxir-pulse (Observability, FinOps & Governance Cloud)<br/>KV-Cache Heatmaps, USD Attribution, Signed Policy Control Plane,<br/>SSO/RBAC & Zero-PII Compliance Audit Vault"]
        MESH["ctxir-mesh (HA Multi-Region KV-Affinity Router)<br/>Cluster-Wide Prefix Index & GPU Autoscaling for vLLM / SGLang"]
    end

    subgraph L2["Layer 2: High-Value Open-Source Developer Products"]
        direction LR
        GATE["ctxir-gate (Cache & Cost Regression CI Bot — Built Today!)<br/>GitHub Action PR Bot + CLI: Lint, Prefix Diff, Cache-Hit % & USD Gate"]
        FLOW["ctxir-flow (Prefix-Native Multi-Agent Runtime)<br/>Stratum-Locked Subagent Forking, Tool Loops & Adaptive Model Tiers"]
        DESK["ctxir-desk (Desktop & IDE Workbench)<br/>VS Code/Cursor Ext (ctxir-vscode) + Tauri Desktop App (Flathub)<br/>Prompt Flamegraphs & Local FinOps"]
        TOOLS["ctxir-mcp (Deterministic MCP Schema Registry)<br/>Canonical Tool-Set Pinning & Versioned Prefix Fingerprints"]
    end

    subgraph L1["Layer 1: Universal SDKs, Adapters & Edge Gateway (Live — v1.12.0+)"]
        direction LR
        PY["ctxir Python SDK (PyO3 ABI3)<br/>wrap_openai, wrap_anthropic, LangChain, Agents"]
        TS["@ctxir/sdk (Zero-Dep TypeScript)<br/>createCtxirFetch, SSE, WebCrypto HMAC"]
        PROXY["ctxir-proxy (Rust / Python Gateway)<br/>Multi-Tenant Quotas, USD Caps, Hot-Reload, /ui"]
        CLI["ctxir CLI & VS Code Extension<br/>Lint, Diff, Sim, Compile, Gate, Status Bar & TreeViews"]
    end

    subgraph L0["Layer 0: Zero-Bloat Rust Engine (ctxir-core — Live)"]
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

## 2. Hot Data Plane vs. Async Telemetry & Control Plane

```mermaid
flowchart LR
    subgraph DEV["Developer & App Surfaces"]
        APP["AI App / ctxir-flow"]
        IDE["ctxir-vscode / ctxir-desk"]
        CI["GitHub Actions / ctxir-gate"]
    end

    subgraph DATA["Hot Data Plane (Sub-Millisecond Rust)"]
        GW["ctxir-proxy Edge Sidecar<br/>Auto-Heal + Canonicalize + HRW Route<br/>Atomic Token & USD Budget Guard"]
        LLM["Upstream LLM / vLLM Fleet"]
    end

    subgraph TELEM["Async Telemetry & Control Plane (Zero Hot-Path Blocking)"]
        OTLP["OTLP Traces & Prometheus Metrics"]
        HOOK["Signed HMAC-SHA256 Webhooks"]
        AUDIT["Sanitized JSONL Audit Log (Zero PII)"]
        POL["Signed Policy & Pricing Distributor"]
        PULSE2["ctxir-pulse (SaaS / Self-Hosted Enterprise)"]
    end

    APP -->|"OpenAI / Anthropic / Gemini Wire API"| GW
    IDE -->|"/ui/inspect, /metrics, /admin/*"| GW
    CI -->|"Prefix Diff + Cache Sim + USD Gate"| GW
    GW -->|"Prefix-Pinned Request"| LLM

    GW -.->|"Non-blocking export"| OTLP
    GW -.->|"Budget / Quota / Failover"| HOOK
    GW -.->|"Metadata-only compliance"| AUDIT
    OTLP --> PULSE2
    HOOK --> PULSE2
    AUDIT --> PULSE2
    PULSE2 -->|"Signed policy.json"| POL
    POL -->|"POST /admin/policy/reload"| GW
```

---

## 3. GitHub Multi-Repository Reference Topology

How repositories reference each other cleanly as the product base grows (incubator inside `ctxir` first, then graduate to independent repos under a dedicated GitHub Organization once each product has its own release cadence):

```mermaid
flowchart TD
    CORE_REPO["github.com/arm00pv/ctxir (Public Core Monorepo)<br/>Publishes: ctxir-core (crates.io), ctxir (PyPI), @ctxir/sdk (npm),<br/>ctxir-proxy (GHCR + Helm), ctxir-vscode, actions/ctxir-gate"]

    GATE_REPO["ctxir-gate (Graduates when standalone PR Action grows)<br/>Pins: ctxir>=1.13,<2.0 (PyPI) + GitHub Marketplace Action"]
    FLOW_REPO["ctxir-flow (Multi-Agent Runtime)<br/>Pins: ctxir>=1.13,<2.0 (PyPI) & @ctxir/sdk (npm)"]
    DESK_REPO["ctxir-desk (Tauri Desktop App — Flathub / Win / Mac)<br/>Pins: ctxir-proxy binary (GitHub Releases SHA256SUMS.txt) + OpenAPI 3.1"]
    PULSE_REPO["ctxir-pulse (Commercial Control Plane — Private/BSL Repo)<br/>Consumes: OpenAPI 3.1 contract, OTLP schema, HMAC webhook spec, JSONL audit schema"]
    INTERNAL_REPO["ctxir-internal (Strictly Private Repo)<br/>Founder Playbooks, Pricing, Legal/TM, Security Ops, GTM"]

    CORE_REPO -->|"PyPI / crates.io / npm SemVer pin"| GATE_REPO
    CORE_REPO -->|"PyPI / npm SemVer pin"| FLOW_REPO
    CORE_REPO -->|"Release binary + OpenAPI 3.1"| DESK_REPO
    CORE_REPO -->|"OTLP + Webhook + Audit contract"| PULSE_REPO
```

**Cross-Repo Coupling Rules**:
1. **Zero fragile Git submodules** — downstream repos always consume versioned artifacts (`PyPI`, `crates.io`, `npm`, `GHCR`, `SHA256SUMS.txt`) and the machine-readable `docs/openapi.json` contract.
2. **Automated upstream sync** — a tag push (`v*`) on `ctxir` can trigger `repository_dispatch` or Dependabot PRs on downstream repos to test compatibility against the latest core release.
3. **Strict public/private boundary** — commercial billing, multi-tenant cloud infra (`ctxir-pulse`), and founder/operations playbooks (`ctxir-internal`) live in private repositories and never leak into the Apache-2.0 public repo.

---

## 4. Product Suite Blueprint & Phased Roadmap

| Priority | Product | Core Problem Solved | `ctxir` Primitives Used | License & Channel |
| --- | --- | --- | --- | --- |
| **Live (Now)** | **`ctxir` + `ctxir-proxy` + `@ctxir/sdk` + `ctxir-vscode`** | Zero-rewrite KV-cache auto-healing, multi-tenant FinOps & governance sidecar + IDE inspector | `ContextFrame`, 5-stratum BLAKE3 hashes, `BpeTokenizer`, HRW router, policy/budget/audit engine | Apache-2.0 (PyPI, npm, crates.io, GHCR, Helm, VS Code/Open VSX) |
| **Phase B1 (Built Now!)** | **`ctxir-gate`** | Blocks Pull Requests that silently bust KV-cache prefixes or inflate inference USD/turn | `lint_frame`, `diff_frames`, `PrefixCacheSimulator`, `PricingModel`, `messages_to_frame` | Apache-2.0 CLI + GitHub Marketplace Action |
| **Phase B2** | **`ctxir-flow`** | Prefix-native multi-agent framework where subagent forks inherit cached prefixes automatically | `fork_subagent`, `slice_for_subagent`, `AdaptiveSession`, MCP canonicalizer, `AgentToolLoop` | Apache-2.0 (Python + TypeScript) |
| **Phase C** | **`ctxir-desk`** | Native cross-platform desktop workbench (also unlocks **Flathub** GUI distribution) | Embeds `ctxir-proxy` + `/ui` inside Tauri + Chrome/Firefox DevTools extension | Apache-2.0 / Freemium (Flathub, Homebrew Cask, Winget) |
| **Phase D** | **`ctxir-pulse`** | Org-wide FinOps attribution, KV-cache heatmaps, centralized policy push, SOC2 zero-PII audit vault | OTLP exporter, Prometheus gauges, HMAC webhooks, `--audit-log`, `/admin/policy/reload` | Commercial SaaS + Self-Hosted Enterprise |
| **Phase E** | **`ctxir-mesh`** | Multi-region HA KV-affinity router & GPU autoscaling controller for vLLM/SGLang fleets | HRW `rank_replicas`, active health probes, shared prefix-affinity index | Enterprise / Kubernetes Operator |

```mermaid
flowchart LR
    P1["Phase A: Public Registries<br/>PyPI, npm, crates.io,<br/>VS Code / Open VSX,<br/>Homebrew & Scoop"]
    P2["Phase B: Viral Dev Pull<br/>ctxir-gate PR Bot (Now!)<br/>+ ctxir-flow Agent SDK"]
    P3["Phase C: Visual Workbench<br/>ctxir-desk (Tauri GUI for<br/>Flathub/Win/Mac) +<br/>Browser DevTools"]
    P4["Phase D: Commercial Scale<br/>ctxir-pulse Cloud &<br/>ctxir-mesh K8s Operator"]

    P1 --> P2 --> P3 --> P4
```

---

## 5. Quantitative Technical & Commercial Viability Study

### A. Measured Technical Effectiveness (Real Benchmarks from `docs/RESEARCH_NOTES.md`)
| Workload / Environment | Measured Result with `ctxir` | Mechanism |
| --- | --- | --- |
| Local Native Ollama (`lfm3-omni`) | **-59.2% steady-state TTFT** | Stratum ordering + volatile line extraction |
| Cloud 763B (`deepseek-v4.1-flash:1214-cloud`) | **0.0% → 96.6% real cloud KV-cache hit rate** | Deterministic canonicalization + ephemeral tail |
| Cloud Multi-Turn Tool Loop (Round 2) | **-62.6% TTFT** (-45.3% steady-state) | Sorted MCP tool schemas + append-only turns |
| Legacy Unmodified App (`ContextMiddleware`) | **94.3% real cloud KV-cache reuse** | Zero-rewrite regex auto-heal of volatile headers |

### B. Customer ROI & Unit Economics Model
Modern LLM providers discount cached input tokens by **50%–75% (OpenAI)** and **90% (Anthropic / DeepSeek)**, while self-hosted GPU clusters (`vLLM` / `SGLang` / `Ollama`) skip redundant prefill FLOPs entirely:

| Customer Profile | Monthly LLM Input Spend | Typical Unmanaged Cache Hit | With `ctxir` (80–90% Hit) | Est. Monthly Savings | Target `ctxir-pulse` Price | Customer ROI |
| --- | --- | --- | --- | --- | --- | --- |
| **Seed AI Startup** | $5,000 / mo | 15% | 85% | $2,400–$3,100 / mo | $0 (OSS) → $199/mo Pro | **12x–15x** |
| **Growth SaaS / Coding Agent** | $35,000 / mo | 20% | 85% | $15,000–$20,000 / mo | $999 / mo Team | **15x–20x** |
| **Enterprise Multi-Tenant AI** | $250,000 / mo | 25% | 85% | $95,000–$135,000 / mo | $5,000–$12,000 / mo Ent. | **10x–20x** |

### C. Key Market Risks & Concrete Mitigations
1. **Risk: Cloud providers auto-optimize prompt caching.**
   - *Reality*: Even with automatic caching (OpenAI, DeepSeek, Gemini), KV-cache matching is **strictly prefix-byte/token exact**. A single timestamp in a system prompt, non-deterministic JSON key order in an MCP tool schema, or mutated early turn destroys 100% of downstream cache reuse. Providers cannot rewrite application logic; `ctxir` fixes it deterministically before tokens ever leave the app or edge proxy.
2. **Risk: Crowded AI Gateway space (LiteLLM, Portkey, Helicone, Kong).**
   - *Differentiation*: Incumbent gateways treat prompts as opaque strings and focus on API key routing or logging. None ship a **zero-bloat Rust BLAKE3 Context-IR**, **deterministic MCP canonicalizer**, **subagent prefix-forking**, **PR-level KV-cache regression bot (`ctxir-gate`)**, or a **single ~2 MB static Rust sidecar with zero Python/Redis dependencies**.
3. **Risk: Enterprise data-privacy objections to SaaS observability.**
   - *Mitigation*: `ctxir` already enforces **metadata-only compliance audit logs (`--audit-log`)** and in-memory API keys. `ctxir-pulse` can deliver full FinOps USD attribution, cache-hit heatmaps, and budget governance **without ever ingesting raw customer prompts or PII**.
4. **Risk: Naming / Trademark collisions.**
   - *Mitigation*: All products use the unified **`ctxir-*`** namespace (`ctxir-gate`, `ctxir-flow`, `ctxir-desk`, `ctxir-pulse`, `ctxir-mesh`) — clean, descriptive, and completely independent of third-party brands.
