"""Phase 15: Zero-Dependency Local HTTP Reverse-Proxy Sidecar (`ctxir proxy`).

Language-agnostic prefix-cache auto-healing proxy for OpenAI Chat Completions
(`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), and Anthropic Messages
(`/v1/messages`). Built purely on Python's standard library (`http.server` + `urllib.request`)
so Node/TypeScript, Go, Java, Rust, Ruby, Python, or `curl` clients gain automatic KV-cache
protection simply by pointing their `BASE_URL` at `http://127.0.0.1:8787`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import queue
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ctxir._core import rank_replicas_hrw
from ctxir.adapters import ContextMiddleware, MiddlewareAudit
from ctxir.integrations import (
    _coerce_message_dict,
    _normalize_anthropic_messages,
    _normalize_responses_input,
)
from ctxir.openapi import get_openapi_json
from ctxir.telemetry import TraceRecorder
from ctxir.ui import DASHBOARD_CSP, get_dashboard_html

_CORS_ALLOW_METHODS = "GET, POST, PUT, DELETE, OPTIONS"
_CORS_ALLOW_HEADERS = (
    "Authorization, Content-Type, X-Ctxir-Api-Key, X-Ctxir-Tenant, "
    "X-Tenant-Id, x-api-key, anthropic-version, anthropic-beta"
)
_CORS_EXPOSE_HEADERS = (
    "X-Ctxir-Auto-Healed, X-Ctxir-Extracted-Count, X-Ctxir-Stable-Prefix-Hash, "
    "X-Ctxir-Affinity-Key, X-Ctxir-Target-Replica, X-Ctxir-Sim-Cache-Hit, "
    "X-RateLimit-Limit, X-RateLimit-Remaining, X-Ctxir-Tenant-Tokens-Used, "
    "X-Ctxir-Tenant-Tokens-Remaining, X-Ctxir-Tenant-Tokens-Limit, Retry-After"
)

# RFC 9110 hop-by-hop headers that must not be forwarded verbatim by a proxy.
_HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        "accept-encoding",
        "x-ctxir-api-key",
    }
)


def parse_otlp_headers(raw: str) -> dict[str, str]:
    """Parse standard OTEL comma-separated `Key=Value` header strings (filtering CRLF)."""
    out: dict[str, str] = {}
    for entry in raw.split(","):
        trimmed = entry.strip()
        if "=" not in trimmed:
            continue
        k, v = trimmed.split("=", 1)
        key = k.strip().replace("\r", "").replace("\n", "")
        val = v.strip().replace("\r", "").replace("\n", "")
        if not key or key.lower() in ("content-type", "content-length", "host"):
            continue
        out[key] = val
    return out


class _TenantRateLimiter:
    """Thread-safe per-tenant continuous token-bucket rate limiter."""

    def __init__(self, rpm: int, burst: int = 0) -> None:
        self.rpm = int(rpm)
        self.burst = int(burst)
        self._buckets: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check(self, tenant: str) -> tuple[bool, int, int]:
        """Return `(allowed, remaining_or_0, retry_after_seconds)`."""
        cap = float(max(1, self.burst if self.burst > 0 else self.rpm))
        rate_per_sec = float(self.rpm) / 60.0
        now = time.monotonic()
        with self._lock:
            if tenant not in self._buckets and len(self._buckets) >= 4096:
                oldest = min(self._buckets.items(), key=lambda kv: kv[1][1])[0]
                del self._buckets[oldest]
            state = self._buckets.get(tenant)
            if state is None:
                state = [cap, now]
                self._buckets[tenant] = state
            elapsed = max(0.0, now - state[1])
            state[0] = min(cap, state[0] + elapsed * rate_per_sec)
            state[1] = now
            if state[0] >= 1.0:
                state[0] -= 1.0
                return True, int(math.floor(state[0])), 0
            needed = 1.0 - state[0]
            retry_after = max(1, int(math.ceil(needed / rate_per_sec)))
            return False, 0, retry_after


def _extract_tenant_key(headers: dict[str, str]) -> str:
    lower = {k.lower(): v for k, v in headers.items()}
    for name in ("x-ctxir-tenant", "x-tenant-id"):
        val = (lower.get(name) or "").strip()
        if val:
            return val
    for auth in ("authorization", "x-api-key"):
        val = (lower.get(auth) or "").strip()
        if val:
            digest = hashlib.sha256(val.encode("utf-8")).hexdigest()[:16]
            return f"key-{digest}"
    return "default"


def _verify_proxy_auth(expected_key: str, headers: Any) -> bool:
    """Constant-time validation against `X-Ctxir-Api-Key` or `Authorization: Bearer ...`."""
    exp = expected_key.encode("utf-8")
    x_key = (headers.get("X-Ctxir-Api-Key") or "").strip()
    if x_key and hmac.compare_digest(x_key.encode("utf-8"), exp):
        return True
    auth = (headers.get("Authorization") or "").strip()
    if auth:
        token = auth[7:] if auth.lower().startswith("bearer ") else auth
        if hmac.compare_digest(token.encode("utf-8"), exp):
            return True
    return False


class _TenantDailyTokenQuota:
    """Thread-safe per-tenant rolling UTC-day input token quota tracker."""

    def __init__(self, daily_limit: int) -> None:
        self.daily_limit = int(daily_limit)
        self._day_epoch = int(time.time()) // 86_400
        self._usage: dict[str, int] = {}
        self._lock = threading.Lock()

    def try_consume(self, tenant: str, tokens: int) -> tuple[bool, int, int, int, bool]:
        """Return `(allowed, used, remaining, retry_after_secs, day_rolled)`."""
        now_s = int(time.time())
        today = now_s // 86_400
        secs_left = max(1, 86_400 - (now_s % 86_400))
        with self._lock:
            rolled = False
            if today != self._day_epoch:
                self._day_epoch = today
                self._usage.clear()
                rolled = True
            current = self._usage.get(tenant, 0)
            nxt = current + max(0, int(tokens))
            if nxt > self.daily_limit:
                return False, current, 0, secs_left, rolled
            if len(self._usage) < 4096 or tenant in self._usage:
                self._usage[tenant] = nxt
            return True, nxt, max(0, self.daily_limit - nxt), 0, rolled


@dataclass
class ProxyConfig:
    """Configuration for [`CtxirProxyServer`]."""

    upstream_base_url: str = "http://127.0.0.1:11434"
    upstream_base_urls: list[str] = field(default_factory=list)
    host: str = "127.0.0.1"
    port: int = 8787
    extract_volatile_ephemerals: bool = True
    strict_lint: bool = False
    anthropic_cache_ttl: str | None = None
    forward_prompt_cache_key: bool = True
    timeout_s: float = 120.0
    kv_capacity_tokens: int = 500_000
    max_body_bytes: int = 20 * 1024 * 1024
    health_check_interval_s: float = 0.0
    health_check_path: str = "/health"
    ca_cert_path: str | None = None
    otlp_endpoint: str | None = None
    otlp_service_name: str = "ctxir-proxy"
    otlp_headers: dict[str, str] = field(default_factory=dict)
    rate_limit_rpm: int = 0
    rate_limit_burst: int = 0
    proxy_api_key: str | None = None
    tenant_daily_tokens: int = 0
    cors_allow_origin: str | None = None
    trace_recorder: TraceRecorder | None = None

    def effective_upstreams(self) -> list[str]:
        if self.upstream_base_urls:
            return [u.rstrip("/") for u in self.upstream_base_urls if u.strip()]
        return [self.upstream_base_url.rstrip("/")]

    @classmethod
    def from_env(cls, **overrides: Any) -> ProxyConfig:
        """Build a [`ProxyConfig`] reading container-friendly `CTXIR_*` environment variables."""
        env_port = os.environ.get("CTXIR_PORT")
        env_health_int = os.environ.get("CTXIR_HEALTH_INTERVAL_S")
        env_strict = os.environ.get("CTXIR_STRICT_LINT", "").strip().lower() in ("1", "true", "yes")
        env_no_extract = os.environ.get("CTXIR_NO_EXTRACT_VOLATILE", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        env_trace = os.environ.get("CTXIR_TRACE_JSONL") or None
        recorder = TraceRecorder(jsonl_path=env_trace) if env_trace else None
        env_upstreams_raw = os.environ.get("CTXIR_UPSTREAMS", "")
        env_upstreams = [u.strip() for u in env_upstreams_raw.split(",") if u.strip()]
        default_upstream = (
            env_upstreams[0]
            if env_upstreams
            else os.environ.get("CTXIR_UPSTREAM", "http://127.0.0.1:11434")
        )
        base_kwargs: dict[str, Any] = {
            "upstream_base_url": default_upstream,
            "upstream_base_urls": env_upstreams,
            "host": os.environ.get("CTXIR_HOST", "127.0.0.1"),
            "port": int(env_port) if env_port else 8787,
            "extract_volatile_ephemerals": not env_no_extract,
            "strict_lint": env_strict,
            "anthropic_cache_ttl": os.environ.get("CTXIR_ANTHROPIC_TTL") or None,
            "health_check_interval_s": float(env_health_int) if env_health_int else 0.0,
            "health_check_path": os.environ.get("CTXIR_HEALTH_PATH", "/health"),
            "ca_cert_path": (os.environ.get("CTXIR_CA_CERT") or "").strip() or None,
            "otlp_endpoint": (os.environ.get("CTXIR_OTLP_ENDPOINT") or "").strip() or None,
            "otlp_service_name": (
                os.environ.get("CTXIR_OTLP_SERVICE_NAME") or "ctxir-proxy"
            ).strip()
            or "ctxir-proxy",
            "otlp_headers": parse_otlp_headers(os.environ.get("CTXIR_OTLP_HEADERS", "")),
            "rate_limit_rpm": int(os.environ.get("CTXIR_RATE_LIMIT_RPM") or "0"),
            "rate_limit_burst": int(os.environ.get("CTXIR_RATE_LIMIT_BURST") or "0"),
            "proxy_api_key": (os.environ.get("CTXIR_PROXY_API_KEY") or "").strip() or None,
            "tenant_daily_tokens": int(os.environ.get("CTXIR_TENANT_DAILY_TOKENS") or "0"),
            "cors_allow_origin": (
                (os.environ.get("CTXIR_CORS_ORIGIN") or "").replace("\r", "").replace("\n", "").strip()
                or None
            ),
            "trace_recorder": recorder,
        }
        for key, value in overrides.items():
            if value is not None:
                base_kwargs[key] = value
        if base_kwargs.get("upstream_base_urls") and "upstream_base_url" not in overrides:
            base_kwargs["upstream_base_url"] = base_kwargs["upstream_base_urls"][0]
        return cls(**base_kwargs)


@dataclass
class ProxyMetrics:
    """Thread-safe runtime metrics exposed at `GET /metrics`."""

    requests_total: int = 0
    healed_requests: int = 0
    passthrough_requests: int = 0
    error_requests: int = 0
    volatile_lines_extracted: int = 0
    failover_events: int = 0
    rate_limited_requests: int = 0
    unauthorized_requests: int = 0
    quota_exceeded_requests: int = 0
    otlp_spans_exported: int = 0
    otlp_export_errors: int = 0
    _sim_hit_sum: float = 0.0
    _sim_hit_count: int = 0
    _unique_prefixes: set[str] = field(default_factory=set)
    _protocol_counts: dict[str, int] = field(default_factory=dict)
    _replica_counts: dict[str, int] = field(default_factory=dict)
    _replica_health: dict[str, bool] = field(default_factory=dict)
    _tenant_tokens_today: dict[str, int] = field(default_factory=dict)
    _recent_events: list[dict[str, Any]] = field(default_factory=list)
    last_stable_prefix_hash: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def init_replicas(self, urls: list[str]) -> None:
        with self._lock:
            for url in urls:
                self._replica_health.setdefault(url, True)

    def set_replica_health(self, url: str, healthy: bool) -> None:
        with self._lock:
            self._replica_health[url] = healthy

    def replica_health_snapshot(self) -> dict[str, bool]:
        with self._lock:
            return dict(sorted(self._replica_health.items()))

    def record_healed(
        self,
        audit: MiddlewareAudit,
        *,
        protocol: str | None = None,
        path: str = "",
        replica: str = "",
    ) -> None:
        with self._lock:
            self.requests_total += 1
            extracted_count = len(audit.extracted_volatile_lines)
            if extracted_count > 0:
                self.healed_requests += 1
                self.volatile_lines_extracted += extracted_count
            self._sim_hit_sum += audit.simulated_cache_hit_ratio
            self._sim_hit_count += 1
            proto = protocol or audit.compiled.provider
            self._protocol_counts[proto] = self._protocol_counts.get(proto, 0) + 1
            if replica:
                self._replica_counts[replica] = self._replica_counts.get(replica, 0) + 1
            sp = audit.frame.stable_prefix_hash()
            if sp:
                self._unique_prefixes.add(sp)
                self.last_stable_prefix_hash = sp
            self._recent_events.append(
                {
                    "protocol": proto,
                    "path": path.split("?", 1)[0] if path else "",
                    "replica": replica,
                    "auto_healed": extracted_count > 0,
                    "extracted_count": extracted_count,
                    "stable_prefix_hash": sp,
                    "simulated_cache_hit_ratio": round(audit.simulated_cache_hit_ratio, 4),
                }
            )
            if len(self._recent_events) > 25:
                del self._recent_events[:-25]

    def record_failover(self) -> None:
        with self._lock:
            self.failover_events += 1

    def record_rate_limited(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.rate_limited_requests += 1

    def record_unauthorized(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.unauthorized_requests += 1

    def record_quota_exceeded(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.quota_exceeded_requests += 1

    def set_tenant_tokens_today(self, tenant: str, used: int) -> None:
        with self._lock:
            if len(self._tenant_tokens_today) >= 4096 and tenant not in self._tenant_tokens_today:
                return
            self._tenant_tokens_today[tenant] = int(used)

    def reset_tenant_tokens_today(self) -> None:
        with self._lock:
            self._tenant_tokens_today.clear()

    def record_otlp_exported(self) -> None:
        with self._lock:
            self.otlp_spans_exported += 1

    def record_otlp_error(self) -> None:
        with self._lock:
            self.otlp_export_errors += 1

    def record_passthrough(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.passthrough_requests += 1

    def record_error(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.error_requests += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_hit = (
                self._sim_hit_sum / self._sim_hit_count if self._sim_hit_count > 0 else 0.0
            )
            return {
                "requests_total": self.requests_total,
                "healed_requests": self.healed_requests,
                "passthrough_requests": self.passthrough_requests,
                "error_requests": self.error_requests,
                "volatile_lines_extracted": self.volatile_lines_extracted,
                "failover_events": self.failover_events,
                "rate_limited_requests": self.rate_limited_requests,
                "unauthorized_requests": self.unauthorized_requests,
                "quota_exceeded_requests": self.quota_exceeded_requests,
                "otlp_spans_exported": self.otlp_spans_exported,
                "otlp_export_errors": self.otlp_export_errors,
                "avg_simulated_cache_hit_ratio": round(avg_hit, 6),
                "unique_stable_prefixes": len(self._unique_prefixes),
                "requests_by_protocol": dict(sorted(self._protocol_counts.items())),
                "requests_by_replica": dict(sorted(self._replica_counts.items())),
                "replica_health": dict(sorted(self._replica_health.items())),
                "tenant_tokens_today": dict(sorted(self._tenant_tokens_today.items())),
                "last_stable_prefix_hash": self.last_stable_prefix_hash,
                "recent_events": list(self._recent_events),
            }

    def to_prometheus(self) -> str:
        """Render live proxy metrics in Prometheus 0.0.4 text exposition format."""
        snap = self.snapshot()
        lines = [
            "# HELP ctxir_proxy_requests_total Total HTTP requests handled by ctxir proxy.",
            "# TYPE ctxir_proxy_requests_total counter",
            f"ctxir_proxy_requests_total {snap['requests_total']}",
            "# HELP ctxir_proxy_healed_requests_total Requests with volatile lines auto-healed out of system prompts.",
            "# TYPE ctxir_proxy_healed_requests_total counter",
            f"ctxir_proxy_healed_requests_total {snap['healed_requests']}",
            "# HELP ctxir_proxy_passthrough_requests_total Requests forwarded without context rewriting.",
            "# TYPE ctxir_proxy_passthrough_requests_total counter",
            f"ctxir_proxy_passthrough_requests_total {snap['passthrough_requests']}",
            "# HELP ctxir_proxy_error_requests_total Requests that failed validation or upstream forwarding.",
            "# TYPE ctxir_proxy_error_requests_total counter",
            f"ctxir_proxy_error_requests_total {snap['error_requests']}",
            "# HELP ctxir_proxy_volatile_lines_extracted_total Volatile timestamp/request-id lines moved to Ephemeral stratum.",
            "# TYPE ctxir_proxy_volatile_lines_extracted_total counter",
            f"ctxir_proxy_volatile_lines_extracted_total {snap['volatile_lines_extracted']}",
            "# HELP ctxir_proxy_failover_events_total Automatic replica failover hops triggered by unreachable primaries.",
            "# TYPE ctxir_proxy_failover_events_total counter",
            f"ctxir_proxy_failover_events_total {snap['failover_events']}",
            "# HELP ctxir_proxy_rate_limited_requests_total LLM requests rejected with HTTP 429 by per-tenant token-bucket rate limiting.",
            "# TYPE ctxir_proxy_rate_limited_requests_total counter",
            f"ctxir_proxy_rate_limited_requests_total {snap['rate_limited_requests']}",
            "# HELP ctxir_proxy_unauthorized_requests_total Requests rejected with HTTP 401 by inbound proxy authentication.",
            "# TYPE ctxir_proxy_unauthorized_requests_total counter",
            f"ctxir_proxy_unauthorized_requests_total {snap['unauthorized_requests']}",
            "# HELP ctxir_proxy_quota_exceeded_requests_total Requests rejected with HTTP 429 by per-tenant daily input token quota.",
            "# TYPE ctxir_proxy_quota_exceeded_requests_total counter",
            f"ctxir_proxy_quota_exceeded_requests_total {snap['quota_exceeded_requests']}",
            "# HELP ctxir_proxy_otlp_spans_exported_total OpenTelemetry OTLP/JSON spans successfully pushed to the configured collector.",
            "# TYPE ctxir_proxy_otlp_spans_exported_total counter",
            f"ctxir_proxy_otlp_spans_exported_total {snap['otlp_spans_exported']}",
            "# HELP ctxir_proxy_otlp_export_errors_total Failed OpenTelemetry OTLP/JSON span export attempts.",
            "# TYPE ctxir_proxy_otlp_export_errors_total counter",
            f"ctxir_proxy_otlp_export_errors_total {snap['otlp_export_errors']}",
            "# HELP ctxir_proxy_avg_simulated_cache_hit_ratio Rolling average simulated KV-cache prefix hit ratio (0.0-1.0).",
            "# TYPE ctxir_proxy_avg_simulated_cache_hit_ratio gauge",
            f"ctxir_proxy_avg_simulated_cache_hit_ratio {snap['avg_simulated_cache_hit_ratio']}",
            "# HELP ctxir_proxy_unique_stable_prefixes Distinct stable prefix BLAKE3 hashes observed.",
            "# TYPE ctxir_proxy_unique_stable_prefixes gauge",
            f"ctxir_proxy_unique_stable_prefixes {snap['unique_stable_prefixes']}",
            "# HELP ctxir_proxy_requests_by_protocol_total Processed LLM requests labeled by wire protocol.",
            "# TYPE ctxir_proxy_requests_by_protocol_total counter",
        ]
        for proto, count in snap["requests_by_protocol"].items():
            safe_proto = str(proto).replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'ctxir_proxy_requests_by_protocol_total{{protocol="{safe_proto}"}} {count}')
        lines.append(
            "# HELP ctxir_proxy_requests_by_replica_total Processed LLM requests labeled by Rendezvous-selected upstream replica."
        )
        lines.append("# TYPE ctxir_proxy_requests_by_replica_total counter")
        for replica, count in snap["requests_by_replica"].items():
            safe_rep = str(replica).replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'ctxir_proxy_requests_by_replica_total{{replica="{safe_rep}"}} {count}')
        lines.append(
            "# HELP ctxir_proxy_replica_healthy Active health status of each configured upstream replica (1=healthy, 0=unhealthy)."
        )
        lines.append("# TYPE ctxir_proxy_replica_healthy gauge")
        for replica, healthy in snap["replica_health"].items():
            safe_rep = str(replica).replace("\\", "\\\\").replace('"', '\\"')
            lines.append(
                f'ctxir_proxy_replica_healthy{{replica="{safe_rep}"}} {1 if healthy else 0}'
            )
        lines.append(
            "# HELP ctxir_proxy_tenant_tokens_today Metered input tokens consumed by each tenant in the current UTC day."
        )
        lines.append("# TYPE ctxir_proxy_tenant_tokens_today gauge")
        for tenant, used in snap["tenant_tokens_today"].items():
            safe_t = str(tenant).replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'ctxir_proxy_tenant_tokens_today{{tenant="{safe_t}"}} {used}')
        return "\n".join(lines) + "\n"


def _detect_route_protocol(path: str) -> str | None:
    """Identify supported LLM wire protocols from an incoming HTTP request path."""
    clean = path.split("?", 1)[0].rstrip("/")
    if clean.endswith("/chat/completions"):
        return "openai"
    if clean.endswith("/responses"):
        return "openai_responses"
    if clean.endswith("/messages"):
        return "anthropic"
    return None


def heal_proxy_payload(
    path: str,
    body: dict[str, Any],
    middleware: ContextMiddleware,
    config: ProxyConfig,
) -> tuple[dict[str, Any], dict[str, str], MiddlewareAudit | None]:
    """Auto-heal a JSON request body for supported OpenAI / Anthropic routes.

    Preserves all non-context fields (`stream`, `response_format`, `tool_choice`, `seed`,
    `thinking`, etc.) for full forward/backward compatibility across SDK versions.
    Returns `(rewritten_body, extra_upstream_headers, audit_or_none)`.
    """
    protocol = _detect_route_protocol(path)
    if protocol is None:
        return body, {}, None

    model = str(body.get("model") or middleware.model or "default")
    tools = body.get("tools")
    temperature = body.get("temperature")

    if protocol == "openai":
        raw_msgs = body.get("messages")
        if not isinstance(raw_msgs, list):
            return body, {}, None
        norm_msgs = [_coerce_message_dict(m) for m in raw_msgs]
        max_tokens = body.get("max_tokens")
        audit = middleware.prepare(
            norm_msgs,
            tools=tools if isinstance(tools, list) else None,
            model=model,
            provider="openai",
            max_tokens=max_tokens if isinstance(max_tokens, int) else None,
            temperature=temperature if isinstance(temperature, (int, float)) else None,
        )
        compiled_payload = audit.compiled.payload
        out = dict(body)
        out["messages"] = compiled_payload["messages"]
        if "tools" in compiled_payload:
            out["tools"] = compiled_payload["tools"]
        if (
            config.forward_prompt_cache_key
            and "prompt_cache_key" in compiled_payload
            and "prompt_cache_key" not in out
        ):
            out["prompt_cache_key"] = compiled_payload["prompt_cache_key"]
        return out, dict(audit.compiled.headers), audit

    if protocol == "openai_responses":
        if "input" not in body and "instructions" not in body:
            return body, {}, None
        norm_msgs = _normalize_responses_input(body.get("instructions"), body.get("input"))
        max_out = body.get("max_output_tokens")
        audit = middleware.prepare(
            norm_msgs,
            tools=tools if isinstance(tools, list) else None,
            model=model,
            provider="openai_responses",
            max_tokens=max_out if isinstance(max_out, int) else None,
            temperature=temperature if isinstance(temperature, (int, float)) else None,
        )
        compiled_payload = audit.compiled.payload
        out = dict(body)
        out["input"] = compiled_payload["input"]
        if "instructions" in compiled_payload:
            out["instructions"] = compiled_payload["instructions"]
        if "tools" in compiled_payload:
            out["tools"] = compiled_payload["tools"]
        if (
            config.forward_prompt_cache_key
            and "prompt_cache_key" in compiled_payload
            and "prompt_cache_key" not in out
        ):
            out["prompt_cache_key"] = compiled_payload["prompt_cache_key"]
        return out, dict(audit.compiled.headers), audit

    # Anthropic Messages API (/v1/messages)
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list):
        return body, {}, None
    norm_msgs = _normalize_anthropic_messages(body.get("system"), raw_msgs)
    max_tokens = body.get("max_tokens")
    audit = middleware.prepare(
        norm_msgs,
        tools=tools if isinstance(tools, list) else None,
        model=model,
        provider="anthropic",
        max_tokens=max_tokens if isinstance(max_tokens, int) else None,
        temperature=temperature if isinstance(temperature, (int, float)) else None,
        anthropic_cache_ttl=config.anthropic_cache_ttl,
    )
    compiled_payload = audit.compiled.payload
    out = dict(body)
    out["messages"] = compiled_payload["messages"]
    if "system" in compiled_payload:
        out["system"] = compiled_payload["system"]
    if "tools" in compiled_payload:
        out["tools"] = compiled_payload["tools"]
    return out, dict(audit.compiled.headers), audit


def _join_upstream_url(base_url: str, request_path: str) -> str:
    """Safely join upstream base URL and incoming path without duplicating `/v1`."""
    base = base_url.rstrip("/")
    path = request_path if request_path.startswith("/") else f"/{request_path}"
    if base.endswith("/v1") and (path == "/v1" or path.startswith("/v1/")):
        path = path[3:] or "/"
    return f"{base}{path}"


def _build_ssl_context(ca_cert_path: str | None) -> ssl.SSLContext | None:
    """Build an SSLContext loading system roots plus an optional custom PEM CA bundle."""
    if not ca_cert_path:
        return None
    if not os.path.isfile(ca_cert_path):
        raise ValueError(f"custom CA bundle not found: {ca_cert_path!r}")
    ctx = ssl.create_default_context()
    try:
        ctx.load_verify_locations(cafile=ca_cert_path)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"failed to load custom CA bundle {ca_cert_path!r}: {exc}") from exc
    return ctx


def _probe_replica_once(
    replica_base: str,
    health_path: str,
    timeout_s: float = 2.0,
    ssl_context: ssl.SSLContext | None = None,
) -> bool:
    """Return True if an upstream replica is reachable (TCP or HTTP status < 500)."""
    if not health_path:
        parsed = urllib.parse.urlparse(replica_base)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            with socket.create_connection((host, port), timeout=timeout_s):
                return True
        except OSError:
            return False

    probe_url = _join_upstream_url(replica_base, health_path)
    req = urllib.request.Request(probe_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_context) as resp:
            return int(resp.status) < 500
    except urllib.error.HTTPError as exc:
        return int(exc.code) < 500
    except Exception:  # noqa: BLE001
        return False


def _build_otlp_proxy_span_payload(
    service_name: str,
    *,
    span_id_num: int,
    start_ns: int,
    end_ns: int,
    protocol: str,
    model: str,
    route: str,
    replica: str,
    auto_healed: bool,
    extracted_count: int,
    sim_cache_hit_ratio: float,
    stable_prefix_hash: str | None,
    affinity_key: str | None,
    http_status: int,
) -> dict[str, Any]:
    raw_trace = stable_prefix_hash or affinity_key or ""
    hex_chars = "".join(c for c in raw_trace if c in "0123456789abcdefABCDEF")[:32]
    trace_id = hex_chars.ljust(32, "0")
    span_id = f"{max(1, span_id_num):016x}"
    attrs: list[dict[str, Any]] = [
        {"key": "ctxir.event", "value": {"stringValue": "proxy_request"}},
        {"key": "gen_ai.system", "value": {"stringValue": protocol}},
        {"key": "gen_ai.request.model", "value": {"stringValue": model}},
        {"key": "http.route", "value": {"stringValue": route}},
        {"key": "http.response.status_code", "value": {"intValue": str(http_status)}},
        {"key": "ctxir.target_replica", "value": {"stringValue": replica}},
        {"key": "ctxir.auto_healed", "value": {"boolValue": auto_healed}},
        {"key": "ctxir.extracted_volatile_count", "value": {"intValue": str(extracted_count)}},
        {"key": "ctxir.sim_cache_hit_ratio", "value": {"doubleValue": float(sim_cache_hit_ratio)}},
    ]
    if stable_prefix_hash:
        attrs.append({"key": "ctxir.stable_prefix_hash", "value": {"stringValue": stable_prefix_hash}})
    if affinity_key:
        attrs.append({"key": "ctxir.affinity_key", "value": {"stringValue": affinity_key}})
    from ctxir import __version__

    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": service_name}}
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "ctxir.proxy", "version": __version__},
                        "spans": [
                            {
                                "traceId": trace_id,
                                "spanId": span_id,
                                "name": "ctxir.proxy_request",
                                "kind": 3,
                                "startTimeUnixNano": str(start_ns),
                                "endTimeUnixNano": str(max(start_ns, end_ns)),
                                "attributes": attrs,
                                "status": {"code": 1 if http_status < 500 else 2},
                            }
                        ],
                    }
                ],
            }
        ]
    }


def _build_handler_class(
    config: ProxyConfig,
    middleware: ContextMiddleware,
    mw_lock: threading.Lock,
    metrics: ProxyMetrics,
    ssl_context: ssl.SSLContext | None = None,
    otlp_queue: queue.Queue[dict[str, Any] | None] | None = None,
    rate_limiter: _TenantRateLimiter | None = None,
    daily_quota: _TenantDailyTokenQuota | None = None,
) -> type[BaseHTTPRequestHandler]:
    class _CtxirProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence default stderr access logs (and never risk leaking secrets/headers).
            return

        def _cors_headers(self, *, preflight: bool = False) -> dict[str, str]:
            origin = (config.cors_allow_origin or "").replace("\r", "").replace("\n", "").strip()
            if not origin:
                return {}
            hdrs = {
                "Access-Control-Allow-Origin": origin,
                "Access-Control-Expose-Headers": _CORS_EXPOSE_HEADERS,
            }
            if preflight:
                hdrs["Access-Control-Allow-Methods"] = _CORS_ALLOW_METHODS
                hdrs["Access-Control-Allow-Headers"] = _CORS_ALLOW_HEADERS
                hdrs["Access-Control-Max-Age"] = "600"
            return hdrs

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            for hk, hv in self._cors_headers().items():
                self.send_header(hk, hv)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _forward_request(self, method: str) -> None:
            req_start_ns = time.time_ns()
            clean_path = self.path.split("?", 1)[0]
            if method == "OPTIONS" and config.cors_allow_origin:
                self.send_response(204)
                for hk, hv in self._cors_headers(preflight=True).items():
                    self.send_header(hk, hv)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return

            if method == "GET" and clean_path == "/openapi.json":
                raw = get_openapi_json().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                for hk, hv in self._cors_headers().items():
                    self.send_header(hk, hv)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return
            if method == "GET" and clean_path in ("/", "/ui"):
                raw = get_dashboard_html().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Security-Policy", DASHBOARD_CSP)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return

            if method == "POST" and clean_path == "/ui/inspect":
                content_length = int(self.headers.get("Content-Length") or "0")
                if content_length > config.max_body_bytes:
                    self._send_json(413, {"error": "request body exceeds max_body_bytes limit"})
                    return
                raw_in = self.rfile.read(content_length) if content_length > 0 else b"{}"
                if config.proxy_api_key and not _verify_proxy_auth(
                    config.proxy_api_key, self.headers
                ):
                    metrics.record_unauthorized()
                    raw = json.dumps(
                        {
                            "error": "unauthorized: valid X-Ctxir-Api-Key or Bearer token required"
                        }
                    ).encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("WWW-Authenticate", 'Bearer realm="ctxir-proxy"')
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                try:
                    envelope = json.loads(raw_in.decode("utf-8"))
                    target_path = str(envelope.get("path") or "/v1/chat/completions")
                    body = envelope.get("body")
                    if not isinstance(body, dict):
                        raise ValueError("`body` must be a JSON object")
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    self._send_json(400, {"error": f"invalid inspect payload: {exc}"})
                    return
                inspect_mw = ContextMiddleware(
                    "openai",
                    "default",
                    anthropic_cache_ttl=config.anthropic_cache_ttl,
                    extract_volatile_ephemerals=config.extract_volatile_ephemerals,
                    strict_lint=False,
                )
                healed, extra_hdrs, audit = heal_proxy_payload(
                    target_path, body, inspect_mw, config
                )
                if audit is None:
                    self._send_json(
                        400,
                        {"error": f"unsupported inspect route or payload for `{target_path}`"},
                    )
                    return
                self._send_json(
                    200,
                    {
                        "path": target_path,
                        "provider": audit.compiled.provider,
                        "auto_healed": bool(audit.extracted_volatile_lines),
                        "extracted_volatile_lines": audit.extracted_volatile_lines,
                        "stable_prefix_hash": audit.frame.stable_prefix_hash(),
                        "lint_clean": audit.lint_report.is_clean,
                        "lint_findings": [
                            {"code": f.code, "severity": f.severity, "message": f.message}
                            for f in audit.lint_report.findings
                        ],
                        "extra_upstream_headers": extra_hdrs,
                        "healed_payload": healed,
                    },
                )
                return

            if method == "GET" and clean_path == "/health":
                from ctxir import __version__

                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "version": __version__,
                        "engine": "python-stdlib",
                        "tls_enabled": True,
                        "custom_ca_loaded": ssl_context is not None,
                        "otlp_enabled": otlp_queue is not None,
                        "proxy_auth_enabled": bool(config.proxy_api_key),
                        "cors_enabled": bool(config.cors_allow_origin),
                        "rate_limit_rpm": config.rate_limit_rpm,
                        "tenant_daily_tokens": config.tenant_daily_tokens,
                        "upstream": config.upstream_base_url,
                        "upstreams": config.effective_upstreams(),
                        "replica_health": metrics.replica_health_snapshot(),
                    },
                )
                return

            if method == "GET" and clean_path == "/metrics":
                self._send_json(200, metrics.snapshot())
                return

            if method == "GET" and clean_path == "/metrics/prometheus":
                raw = metrics.to_prometheus().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return

            content_length = int(self.headers.get("Content-Length") or "0")
            if content_length > config.max_body_bytes:
                metrics.record_error()
                self._send_json(413, {"error": "request body exceeds max_body_bytes limit"})
                return

            raw_body = self.rfile.read(content_length) if content_length > 0 else b""

            if config.proxy_api_key and not _verify_proxy_auth(config.proxy_api_key, self.headers):
                metrics.record_unauthorized()
                raw = json.dumps(
                    {"error": "unauthorized: valid X-Ctxir-Api-Key or Bearer token required"}
                ).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("WWW-Authenticate", 'Bearer realm="ctxir-proxy"')
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return
            forward_headers: dict[str, str] = {}
            for k, v in self.headers.items():
                if k.lower() not in _HOP_BY_HOP_HEADERS:
                    forward_headers[k] = v
            tenant_key = _extract_tenant_key(forward_headers)

            ctxir_resp_headers: dict[str, str] = self._cors_headers()
            if (
                rate_limiter is not None
                and method == "POST"
                and _detect_route_protocol(self.path) is not None
            ):
                allowed, remaining, retry_after = rate_limiter.check(tenant_key)
                if not allowed:
                    metrics.record_rate_limited()
                    raw = json.dumps(
                        {"error": "rate limit exceeded", "retry_after_seconds": retry_after}
                    ).encode("utf-8")
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", str(retry_after))
                    self.send_header("X-RateLimit-Limit", str(config.rate_limit_rpm))
                    self.send_header("X-RateLimit-Remaining", "0")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                ctxir_resp_headers["X-RateLimit-Limit"] = str(config.rate_limit_rpm)
                ctxir_resp_headers["X-RateLimit-Remaining"] = str(remaining)

            audit: MiddlewareAudit | None = None
            is_stream = False
            outgoing_body = raw_body
            affinity_key: str | None = None

            if method == "POST" and raw_body and _detect_route_protocol(self.path) is not None:
                try:
                    parsed = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    metrics.record_error()
                    self._send_json(400, {"error": f"invalid JSON request body: {exc}"})
                    return

                if isinstance(parsed, dict):
                    is_stream = bool(parsed.get("stream"))
                    try:
                        with mw_lock:
                            healed_body, extra_hdrs, audit = heal_proxy_payload(
                                self.path, parsed, middleware, config
                            )
                    except ValueError as exc:
                        metrics.record_error()
                        self._send_json(422, {"error": str(exc)})
                        return

                    if audit is not None:
                        if daily_quota is not None:
                            req_tokens = int(audit.frame.estimated_tokens())
                            q_ok, q_used, q_rem, q_retry, q_rolled = daily_quota.try_consume(
                                tenant_key, req_tokens
                            )
                            if not q_ok:
                                metrics.record_quota_exceeded()
                                raw = json.dumps(
                                    {
                                        "error": "tenant daily token quota exceeded",
                                        "tokens_used": q_used,
                                        "tokens_requested": req_tokens,
                                        "tokens_limit": config.tenant_daily_tokens,
                                        "retry_after_seconds": q_retry,
                                    }
                                ).encode("utf-8")
                                self.send_response(429)
                                self.send_header("Content-Type", "application/json")
                                self.send_header("Retry-After", str(q_retry))
                                self.send_header("X-Ctxir-Tenant-Tokens-Used", str(q_used))
                                self.send_header("X-Ctxir-Tenant-Tokens-Remaining", "0")
                                self.send_header(
                                    "X-Ctxir-Tenant-Tokens-Limit", str(config.tenant_daily_tokens)
                                )
                                self.send_header("Content-Length", str(len(raw)))
                                self.send_header("Connection", "close")
                                self.end_headers()
                                self.wfile.write(raw)
                                return
                            if q_rolled:
                                metrics.reset_tenant_tokens_today()
                            metrics.set_tenant_tokens_today(tenant_key, q_used)
                            ctxir_resp_headers["X-Ctxir-Tenant-Tokens-Used"] = str(q_used)
                            ctxir_resp_headers["X-Ctxir-Tenant-Tokens-Remaining"] = str(q_rem)
                            ctxir_resp_headers["X-Ctxir-Tenant-Tokens-Limit"] = str(
                                config.tenant_daily_tokens
                            )
                        outgoing_body = json.dumps(healed_body).encode("utf-8")
                        forward_headers["Content-Type"] = "application/json"
                        for hk, hv in extra_hdrs.items():
                            # Preserve client-supplied header if already present
                            if not any(existing.lower() == hk.lower() for existing in forward_headers):
                                forward_headers[hk] = hv
                        affinity_key = (
                            audit.frame.fork_through("memory_slice").root_prefix_hash()
                            or audit.frame.stable_prefix_hash()
                        )
                        if affinity_key:
                            forward_headers["X-Ctxir-Affinity-Key"] = affinity_key
                        sp_hdr = audit.frame.stable_prefix_hash()
                        if sp_hdr:
                            forward_headers["X-Ctxir-Stable-Prefix-Hash"] = sp_hdr
                    else:
                        metrics.record_passthrough()
            else:
                metrics.record_passthrough()

            # Rank replicas via BLAKE3 Rendezvous Hashing (HRW), placing proactively-healthy
            # replicas first and demoting known-unhealthy replicas to last-resort failover.
            upstreams = config.effective_upstreams()
            if len(upstreams) > 1:
                ranked = rank_replicas_hrw(affinity_key or clean_path, upstreams)
                health_map = metrics.replica_health_snapshot()
                healthy_reps = [r for r in ranked if health_map.get(r, True)]
                unhealthy_reps = [r for r in ranked if not health_map.get(r, True)]
                candidate_replicas = healthy_reps + unhealthy_reps
            else:
                candidate_replicas = upstreams

            if audit is not None:
                ctxir_resp_headers["X-Ctxir-Auto-Healed"] = (
                    "true" if audit.extracted_volatile_lines else "false"
                )
                ctxir_resp_headers["X-Ctxir-Extracted-Count"] = str(
                    len(audit.extracted_volatile_lines)
                )
                sp_hash = audit.frame.stable_prefix_hash()
                if sp_hash:
                    ctxir_resp_headers["X-Ctxir-Stable-Prefix-Hash"] = sp_hash
                if affinity_key:
                    ctxir_resp_headers["X-Ctxir-Affinity-Key"] = affinity_key
                ctxir_resp_headers["X-Ctxir-Sim-Cache-Hit"] = (
                    f"{audit.simulated_cache_hit_ratio:.4f}"
                )

            last_connect_exc: Exception | None = None
            for attempt, replica_base in enumerate(candidate_replicas):
                target_url = _join_upstream_url(replica_base, self.path)
                req = urllib.request.Request(
                    target_url,
                    data=outgoing_body if method in ("POST", "PUT", "PATCH") else None,
                    headers=forward_headers,
                    method=method,
                )
                try:
                    with urllib.request.urlopen(
                        req, timeout=config.timeout_s, context=ssl_context
                    ) as upstream:
                        if attempt > 0:
                            metrics.record_failover()
                        ctxir_resp_headers["X-Ctxir-Target-Replica"] = replica_base
                        if audit is not None:
                            metrics.record_healed(
                                audit,
                                protocol=_detect_route_protocol(self.path),
                                path=self.path,
                                replica=replica_base,
                            )
                            if config.trace_recorder is not None:
                                config.trace_recorder.record(
                                    "proxy_request",
                                    model=audit.compiled.model,
                                    provider=audit.compiled.provider,
                                    action=(
                                        "auto_healed"
                                        if audit.extracted_volatile_lines
                                        else "passthrough"
                                    ),
                                    stable_prefix_hash=audit.frame.stable_prefix_hash(),
                                    verified=not audit.lint_report.has_errors,
                                    attributes={
                                        "path": clean_path,
                                        "replica": replica_base,
                                        "affinity_key": affinity_key,
                                        "extracted_volatile_count": len(
                                            audit.extracted_volatile_lines
                                        ),
                                        "simulated_cache_hit_ratio": audit.simulated_cache_hit_ratio,
                                        "stream": is_stream,
                                    },
                                )
                        status = upstream.status
                        upstream_ct = upstream.headers.get("Content-Type", "application/json")
                        streaming_resp = is_stream or ("text/event-stream" in upstream_ct.lower())

                        if streaming_resp:
                            self.send_response(status)
                            for hk, hv in upstream.headers.items():
                                if hk.lower() not in _HOP_BY_HOP_HEADERS:
                                    self.send_header(hk, hv)
                            for hk, hv in ctxir_resp_headers.items():
                                self.send_header(hk, hv)
                            self.send_header("Connection", "close")
                            self.end_headers()
                            while True:
                                chunk = upstream.readline()
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                self.wfile.flush()
                        else:
                            resp_bytes = upstream.read()
                            self.send_response(status)
                            for hk, hv in upstream.headers.items():
                                if hk.lower() not in _HOP_BY_HOP_HEADERS:
                                    self.send_header(hk, hv)
                            for hk, hv in ctxir_resp_headers.items():
                                self.send_header(hk, hv)
                            self.send_header("Content-Length", str(len(resp_bytes)))
                            self.send_header("Connection", "close")
                            self.end_headers()
                            self.wfile.write(resp_bytes)
                        if otlp_queue is not None and audit is not None:
                            try:
                                otlp_queue.put_nowait(
                                    {
                                        "start_ns": req_start_ns,
                                        "end_ns": time.time_ns(),
                                        "protocol": _detect_route_protocol(self.path) or "openai",
                                        "model": audit.compiled.model,
                                        "route": clean_path,
                                        "replica": replica_base,
                                        "auto_healed": bool(audit.extracted_volatile_lines),
                                        "extracted_count": len(audit.extracted_volatile_lines),
                                        "sim_cache_hit_ratio": audit.simulated_cache_hit_ratio,
                                        "stable_prefix_hash": audit.frame.stable_prefix_hash(),
                                        "affinity_key": affinity_key,
                                        "http_status": int(status),
                                    }
                                )
                            except queue.Full:
                                pass
                        return
                except urllib.error.HTTPError as exc:
                    if attempt > 0:
                        metrics.record_failover()
                    ctxir_resp_headers["X-Ctxir-Target-Replica"] = replica_base
                    if audit is not None:
                        metrics.record_healed(
                            audit,
                            protocol=_detect_route_protocol(self.path),
                            path=self.path,
                            replica=replica_base,
                        )
                    err_body = exc.read()
                    self.send_response(exc.code)
                    self.send_header(
                        "Content-Type", exc.headers.get("Content-Type", "application/json")
                    )
                    for hk, hv in ctxir_resp_headers.items():
                        self.send_header(hk, hv)
                    self.send_header("Content-Length", str(len(err_body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(err_body)
                    return
                except Exception as exc:  # noqa: BLE001
                    last_connect_exc = exc
                    continue

            metrics.record_error()
            self._send_json(502, {"error": f"upstream proxy error: {last_connect_exc}"})

        def do_GET(self) -> None:  # noqa: N802
            self._forward_request("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._forward_request("POST")

        def do_PUT(self) -> None:  # noqa: N802
            self._forward_request("PUT")

        def do_DELETE(self) -> None:  # noqa: N802
            self._forward_request("DELETE")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._forward_request("OPTIONS")

    return _CtxirProxyHandler


class CtxirProxyServer:
    """Embeddable & CLI-runnable zero-dependency prefix-cache reverse proxy."""

    def __init__(
        self,
        config: ProxyConfig | None = None,
        *,
        middleware: ContextMiddleware | None = None,
    ) -> None:
        self.config = config or ProxyConfig()
        self.middleware = middleware or ContextMiddleware(
            "openai",
            "default",
            anthropic_cache_ttl=self.config.anthropic_cache_ttl,
            extract_volatile_ephemerals=self.config.extract_volatile_ephemerals,
            strict_lint=self.config.strict_lint,
            kv_capacity_tokens=self.config.kv_capacity_tokens,
            trace_recorder=self.config.trace_recorder,
        )
        self.metrics = ProxyMetrics()
        self.metrics.init_replicas(self.config.effective_upstreams())
        self._ssl_context = _build_ssl_context(self.config.ca_cert_path)
        self._otlp_queue: queue.Queue[dict[str, Any] | None] | None = (
            queue.Queue(maxsize=1024) if self.config.otlp_endpoint else None
        )
        self._otlp_thread: threading.Thread | None = None
        self._otlp_span_seq = 0
        self._rate_limiter = (
            _TenantRateLimiter(self.config.rate_limit_rpm, self.config.rate_limit_burst)
            if self.config.rate_limit_rpm > 0
            else None
        )
        self._daily_quota = (
            _TenantDailyTokenQuota(self.config.tenant_daily_tokens)
            if self.config.tenant_daily_tokens > 0
            else None
        )
        self._mw_lock = threading.Lock()
        handler_cls = _build_handler_class(
            self.config,
            self.middleware,
            self._mw_lock,
            self.metrics,
            ssl_context=self._ssl_context,
            otlp_queue=self._otlp_queue,
            rate_limiter=self._rate_limiter,
            daily_quota=self._daily_quota,
        )
        self._httpd = ThreadingHTTPServer((self.config.host, self.config.port), handler_cls)
        self._thread: threading.Thread | None = None
        self._probe_stop = threading.Event()
        self._probe_thread: threading.Thread | None = None

    def _run_otlp_loop(self) -> None:
        assert self._otlp_queue is not None and self.config.otlp_endpoint
        endpoint = self.config.otlp_endpoint.rstrip("/")
        parsed = urllib.parse.urlparse(endpoint)
        if not parsed.path or parsed.path == "/":
            endpoint = f"{endpoint}/v1/traces"
        while True:
            item = self._otlp_queue.get()
            if item is None:
                break
            self._otlp_span_seq += 1
            payload = _build_otlp_proxy_span_payload(
                self.config.otlp_service_name,
                span_id_num=self._otlp_span_seq,
                **item,
            )
            otlp_hdrs = {"Content-Type": "application/json"}
            otlp_hdrs.update(self.config.otlp_headers)
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers=otlp_hdrs,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5.0, context=self._ssl_context) as resp:
                    if 200 <= int(resp.status) < 300:
                        self.metrics.record_otlp_exported()
                    else:
                        self.metrics.record_otlp_error()
            except Exception:  # noqa: BLE001
                self.metrics.record_otlp_error()

    def _start_otlp_worker(self) -> None:
        if self._otlp_queue is not None and self._otlp_thread is None:
            self._otlp_thread = threading.Thread(target=self._run_otlp_loop, daemon=True)
            self._otlp_thread.start()

    def _run_probe_loop(self) -> None:
        interval = self.config.health_check_interval_s
        while not self._probe_stop.is_set():
            for replica in self.config.effective_upstreams():
                if self._probe_stop.is_set():
                    break
                ok = _probe_replica_once(
                    replica, self.config.health_check_path, ssl_context=self._ssl_context
                )
                self.metrics.set_replica_health(replica, ok)
            self._probe_stop.wait(timeout=interval)

    def _start_prober(self) -> None:
        if self.config.health_check_interval_s > 0.0 and self._probe_thread is None:
            self._probe_stop.clear()
            self._probe_thread = threading.Thread(target=self._run_probe_loop, daemon=True)
            self._probe_thread.start()

    @property
    def host(self) -> str:
        return str(self._httpd.server_address[0])

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> CtxirProxyServer:
        """Start serving in a daemon background thread (and active health prober if enabled)."""
        self._start_otlp_worker()
        self._start_prober()
        if self._thread is None:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Serve synchronously until interrupted."""
        self._start_otlp_worker()
        self._start_prober()
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        """Stop the HTTP server, background health prober, OTLP worker, and release socket."""
        self._probe_stop.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._probe_thread is not None:
            self._probe_thread.join(timeout=5.0)
            self._probe_thread = None
        if self._otlp_queue is not None and self._otlp_thread is not None:
            try:
                self._otlp_queue.put_nowait(None)
            except queue.Full:
                pass
            self._otlp_thread.join(timeout=5.0)
            self._otlp_thread = None

    def __enter__(self) -> CtxirProxyServer:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.shutdown()


__all__ = [
    "CtxirProxyServer",
    "ProxyConfig",
    "ProxyMetrics",
    "heal_proxy_payload",
    "parse_otlp_headers",
]
