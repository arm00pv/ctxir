# ctxir-flow

[![CI](https://github.com/arm00pv/ctxir-flow/actions/workflows/ci.yml/badge.svg)](https://github.com/arm00pv/ctxir-flow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Powered by ctxir](https://img.shields.io/badge/powered%20by-ctxir%20%3E%3D1.18.0-orange.svg)](https://github.com/arm00pv/ctxir)

**Prefix-native multi-agent workflow framework built on [`ctxir`](https://github.com/arm00pv/ctxir).**

Write normal, typed multi-agent workflows in 15 lines of Python — and get **50–88% lower token bills, 2–3x faster prefill, deterministic MCP/OpenAI tool pinning, automatic local-Ollama-to-cloud spillover, and CI KV-cache regression gates *by construction*.**

> Built directly on **`ctxir>=1.18.0`** (the Rust `ctxir-core` prefix-cache compiler) with **zero other third-party runtime dependencies**.

## Install

```bash
pip install "git+https://github.com/arm00pv/ctxir-flow.git"
```

## Why `ctxir-flow`?

Traditional agent frameworks silently re-serialize system prompts, shuffle tool schemas, and dump dynamic metadata at the top of every handoff — busting LLM KV caches on every step.

`ctxir-flow` makes KV-cache thrashing **structurally impossible**:
1. **Immutable Shared Root Prefix (`ctxir.ContextFrame`)**: `ToolSet` + `PinnedPrefix` + `MemorySlice` are compiled once and forked via `fork_through("memory_slice")` across every sequential agent and parallel subagent branch — guaranteeing 100% shared prefix BLAKE3 hashes.
2. **Typed Structured Outputs with Auto-Healing Retries**: pass any standard Python `@dataclass` (or Pydantic `BaseModel`) as `output_type=`; `ctxir-flow` emits canonical sorted JSON Schemas, validates responses, and self-heals schema errors automatically.
3. **Deterministic `@flow.tool` Pinning & Epoch Compaction**: tool definitions are sorted and BLAKE3-fingerprinted via `ctxir.canonicalize_mcp_tools`, and verbose tool outputs are compacted at prefix-safe epoch checkpoints (`compact_tool_chars`).
4. **Hybrid Local-to-Cloud Execution (`HybridModel`)**: keep short turns free on local Ollama (`lfm3:latest`) and automatically spill oversized contexts or primary outages to cloud models (`deepseek-v4.1-flash:1214-cloud`, OpenAI, Anthropic).
5. **CI Cost & Cache Gates Built In**: every run exports `.ctxir-trace.json` verifiable via `result.assert_cache_budget(...)` or `ctxir-flow gate`.

## 15-Line Quickstart

```python
from dataclasses import dataclass
from ctxir_flow import Flow, Model

@dataclass
class AuditVerdict:
    approved: bool
    summary: str
    risk_score: int

flow = Flow(
    name="pr-reviewer",
    shared_context="You are a deterministic Rust & Python security review team...",
    model=Model.ollama("deepseek-v4.1-flash:1214-cloud"),  # or Model.openai("gpt-4o-mini")
)

@flow.agent(output_type=AuditVerdict)
def security_audit(ctx):
    """Audit the diff for vulnerabilities and return AuditVerdict JSON."""
    return ctx.task

@flow.agent
def release_notes(ctx):
    """Write a 2-sentence changelog entry based on the task and security audit."""
    return ctx.task

result = flow.run("Added per-tenant rate limiting to /v1/chat/completions.")
result.assert_cache_budget(min_warm_hit_ratio=0.75)
result.save_trace("run.ctxir-trace.json")
print(result.output_of("security_audit"))
```

## Hybrid Local Ollama -> Cloud Spillover

```python
from ctxir_flow import Flow, HybridModel, Model

model = HybridModel(
    local=Model.ollama("lfm3:latest"),
    cloud=Model.ollama("deepseek-v4.1-flash:1214-cloud"),
    spillover_above_tokens=3000,
    compact_tool_chars=600,
)
```

## CLI

```bash
ctxir-flow init my-agents
ctxir-flow inspect run.ctxir-trace.json
ctxir-flow gate run.ctxir-trace.json --min-hit 0.75 --max-cost-usd 0.05
ctxir-flow bench --model deepseek-v4.1-flash:1214-cloud
```

## Ecosystem

- Core Rust + Python engine & proxy: [`arm00pv/ctxir`](https://github.com/arm00pv/ctxir) (`pip install ctxir`)
- Prefix-native multi-agent framework: [`arm00pv/ctxir-flow`](https://github.com/arm00pv/ctxir-flow)
