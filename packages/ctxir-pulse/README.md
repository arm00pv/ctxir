# ctxir-pulse

[![CI](https://github.com/arm00pv/ctxir-pulse/actions/workflows/ci.yml/badge.svg)](https://github.com/arm00pv/ctxir-pulse/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Powered by ctxir](https://img.shields.io/badge/powered%20by-ctxir%20%3E%3D1.18.0-orange.svg)](https://github.com/arm00pv/ctxir)

**Self-hostable AI FinOps, multi-cluster KV-cache telemetry collector, executive ROI dashboard, and centralized policy control plane built on [`ctxir`](https://github.com/arm00pv/ctxir).**

> Built directly on **`ctxir>=1.18.0`** with **zero other third-party runtime dependencies** (SQLite WAL + stdlib HTTP + zero-build dark HTML dashboard).

## What `ctxir-pulse` Gives Your Org

1. **Unified OTLP + Governance Collector**: ingests OpenTelemetry OTLP/JSON traces (`/ingest/otlp`, `/v1/traces`) from fleets of **`ctxir-proxy`** edge sidecars and **`ctxir-flow`** multi-agent pipelines, plus HMAC-SHA256 verified webhooks (`/ingest/webhook`) and zero-PII audit logs (`/ingest/audit`).
2. **Executive FinOps ROI & CSV Reporting (`/api/report`, `/api/report.csv`)**: reconciles real upstream `cached_tokens` vs simulated cache savings, computes effective KV-cache discount %, per-tenant spend attribution, and projected annualized USD savings — exportable to Finance in 1 click.
3. **Live Multi-Cluster Fleet Registry & Policy Broadcast (`/api/clusters`, `/api/clusters/broadcast-policy`)**: register edge `ctxir-proxy` clusters, probe live `/health` + hit ratios, and hot-reload tenant budgets/rate-limits fleet-wide with SHA-256 revision history.
4. **Real-Time Anomaly Alerts**: fire Slack/PagerDuty webhooks on KV-cache hit-ratio drops (`--alert-min-hit-ratio`), per-tenant spend cap breaches (`--alert-max-tenant-cost-usd`), or span latency spikes (`--alert-max-latency-ms`).
5. **Built-In Dark Glassmorphic Dashboard (`/dashboard`)**: zero-build UI with in-memory admin API key support (never persisted to `localStorage`).

## Quickstart

```bash
pip install "git+https://github.com/arm00pv/ctxir-pulse.git"

# Try an instant offline FinOps demo with realistic multi-tenant spans:
ctxir-pulse demo

# Start the persistent SQLite control plane + live dashboard at http://127.0.0.1:8790/dashboard:
ctxir-pulse serve --port 8790 --db ctxir-pulse.db \
  --alert-min-hit-ratio 0.60 \
  --alert-max-tenant-cost-usd 50.0 \
  --alert-max-latency-ms 5000

# Register an edge ctxir-proxy cluster & inspect executive ROI:
ctxir-pulse register --name prod-us-east --proxy-url http://127.0.0.1:8787
ctxir-pulse report --since-hours 24 --csv finops.csv
```

## Connect `ctxir-proxy` & `ctxir-flow`

```bash
# Edge sidecar pushing live OTLP spans to ctxir-pulse:
ctxir-proxy --port 8787 --upstream https://api.openai.com \
  --otlp-endpoint http://127.0.0.1:8790/ingest/otlp
```

```python
from ctxir_flow import Flow, Model

flow = Flow(
    name="pr-reviewer",
    shared_context="...",
    model=Model.ollama("deepseek-v4.1-flash:1214-cloud"),
    tenant="platform-eng",
    pulse_url="http://127.0.0.1:8790/ingest/otlp",
)
```

## Container & Kubernetes Deployment (GHCR + Helm OCI)

```bash
# Run prebuilt non-root container directly from GHCR:
docker run --rm -p 8790:8790 -v pulse-data:/data ghcr.io/arm00pv/ctxir-pulse:latest

# Or deploy on Kubernetes with Helm OCI (zero git clone required):
helm upgrade --install ctxir-pulse oci://ghcr.io/arm00pv/charts/ctxir-pulse \
  --namespace ai-infra --create-namespace \
  --set persistence.enabled=true \
  --set serviceMonitor.enabled=true
```

## Ecosystem

- **Layer 1 Core Engine & Proxy**: [`arm00pv/ctxir`](https://github.com/arm00pv/ctxir) (`pip install ctxir`, `npm install @ctxir/sdk`)
- **Layer 2 Multi-Agent Framework**: [`arm00pv/ctxir-flow`](https://github.com/arm00pv/ctxir-flow) (Python + TypeScript `@ctxir/flow`)
- **Layer 3 FinOps & Fleet Control Plane**: [`arm00pv/ctxir-pulse`](https://github.com/arm00pv/ctxir-pulse)
