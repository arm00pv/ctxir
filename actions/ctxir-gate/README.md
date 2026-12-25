# `ctxir-gate` — KV-Cache & FinOps PR Gate Action

[![CI](https://github.com/arm00pv/ctxir-gate/actions/workflows/ci.yml/badge.svg)](https://github.com/arm00pv/ctxir-gate/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Powered by ctxir](https://img.shields.io/badge/powered%20by-ctxir%20%3E%3D1.18.0-orange.svg)](https://github.com/arm00pv/ctxir)

Drop-in GitHub Action that blocks Pull Requests that silently bust LLM KV-cache prefixes or inflate inference USD costs.

Works natively with:
- **`ctxir` frame traces** (JSON / JSONL from `ctxir`, `ContextFrame`, or `ctxir-proxy`)
- **`ctxir-flow` multi-agent traces** (`ctxir-flow.trace.v1` from Python `ctxir-flow` OR TypeScript `@ctxir/flow`)

## Quickstart (`.github/workflows/ctxir-gate.yml`)

```yaml
name: KV-Cache & FinOps Gate
on: [pull_request]

permissions:
  contents: read
  pull-requests: write

jobs:
  ctxir-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: arm00pv/ctxir-gate@v1
        with:
          candidate: traces/run.ctxir-trace.json
          baseline: traces/baseline.ctxir-trace.json
          min-hit-ratio: "0.75"
          max-cost-increase-pct: "10"
          comment-pr: "true"
```

## Ecosystem

- **Layer 1 Core Engine & Proxy**: [`arm00pv/ctxir`](https://github.com/arm00pv/ctxir)
- **Layer 2 Multi-Agent Framework**: [`arm00pv/ctxir-flow`](https://github.com/arm00pv/ctxir-flow)
- **Layer 2 PR Cache & Cost Gate**: [`arm00pv/ctxir-gate`](https://github.com/arm00pv/ctxir-gate)
- **Layer 3 FinOps & Fleet Control Plane**: [`arm00pv/ctxir-pulse`](https://github.com/arm00pv/ctxir-pulse)
