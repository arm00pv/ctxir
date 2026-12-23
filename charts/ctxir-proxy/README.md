# `ctxir-proxy` Helm Chart

Production-hardened Helm v3 chart deploying the `ctxir` prefix-cache-safe HTTP/HTTPS reverse proxy (`ghcr.io/arm00pv/ctxir`), multi-replica BLAKE3 Rendezvous (HRW) KV-cache affinity router, active background replica health prober, built-in `/ui` Web Dashboard, and Prometheus/Grafana observability.

## Install

### 1. Direct from GHCR OCI Registry (Zero Clone Required)
```bash
helm upgrade --install ctxir-proxy oci://ghcr.io/arm00pv/charts/ctxir-proxy \
  --version 1.3.0 \
  --namespace ai-infra --create-namespace \
  --set proxy.upstream=https://api.openai.com \
  --set proxy.otlpEndpoint=http://otel-collector:4318/v1/traces
```

### 2. Local Checkout (Single Cloud HTTPS Upstream)
```bash
helm upgrade --install ctxir-proxy ./charts/ctxir-proxy \
  --namespace ai-infra --create-namespace \
  --set proxy.upstream=https://api.openai.com
```

### 2. Multi-Replica GPU Cluster (vLLM / SGLang) with HRW Affinity & Active Health Probing
```bash
helm upgrade --install ctxir-proxy ./charts/ctxir-proxy \
  --namespace ai-infra --create-namespace \
  --set 'proxy.upstreams={http://vllm-0.vllm-headless:8000,http://vllm-1.vllm-headless:8000,http://vllm-2.vllm-headless:8000}' \
  --set proxy.healthIntervalSeconds=5 \
  --set serviceMonitor.enabled=true \
  --set grafanaDashboard.enabled=true \
  --set podDisruptionBudget.enabled=true
```

### 3. Enterprise Internal-PKI HTTPS Gateway (`CTXIR_CA_CERT`)
```bash
kubectl -n ai-infra create secret generic corp-ca-bundle --from-file=ca.pem=/path/to/corp-root-ca.pem

helm upgrade --install ctxir-proxy ./charts/ctxir-proxy \
  --namespace ai-infra \
  --set proxy.upstream=https://llm-gateway.corp.internal \
  --set proxy.customCa.existingSecret=corp-ca-bundle \
  --set proxy.customCa.key=ca.pem
```

## Security Defaults
- Non-root UID/GID `10001`, `runAsNonRoot: true`, `RuntimeDefault` seccomp profile
- `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`, all Linux capabilities dropped (`ALL`)
- Liveness & readiness probes wired to `GET /health`
