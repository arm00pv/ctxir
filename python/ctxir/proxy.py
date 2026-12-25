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
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, replace as dataclass_replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ctxir._core import PricingModel, rank_replicas_hrw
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
    "X-Ctxir-Est-Cost-Usd, X-Ctxir-Est-Savings-Usd, "
    "X-Ctxir-Upstream-Prompt-Tokens, X-Ctxir-Upstream-Cached-Tokens, "
    "X-Ctxir-Compacted-Tools, X-Ctxir-Diff-Healed-Lines, X-Ctxir-Queue-Reordered, X-Ctxir-Spillover, "
    "X-RateLimit-Limit, X-RateLimit-Remaining, X-Ctxir-Tenant-Tokens-Used, "
    "X-Ctxir-Tenant-Tokens-Remaining, X-Ctxir-Tenant-Tokens-Limit, "
    "X-Ctxir-Tenant-Budget-Used-Usd, X-Ctxir-Tenant-Budget-Remaining-Usd, "
    "X-Ctxir-Tenant-Budget-Limit-Usd, Retry-After"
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
        "expect",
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


def hmac_sha256_hex(secret: bytes | str, message: bytes) -> str:
    """Compute RFC 2104 HMAC-SHA256 lowercase hex digest using stdlib hmac+hashlib."""
    key_bytes = secret.encode("utf-8") if isinstance(secret, str) else secret
    return hmac.new(key_bytes, message, hashlib.sha256).hexdigest()


def resolve_pricing_profile(profile: str) -> tuple[str, PricingModel]:
    """Resolve a pricing profile (`vllm`, `openai`, or `anthropic`) to a [`PricingModel`]."""
    norm = (profile or "").strip().lower()
    if norm in ("", "vllm", "vllm_cluster"):
        return "vllm", PricingModel.vllm_cluster()
    if norm in ("openai", "openai_like"):
        return "openai", PricingModel.openai_like()
    if norm in ("anthropic", "anthropic_like"):
        return "anthropic", PricingModel.anthropic_like()
    raise ValueError(
        f"invalid pricing_profile {profile!r}: expected 'vllm', 'openai', or 'anthropic'"
    )


@dataclass
class TenantPolicy:
    """Per-tenant governance tier (omitted fields inherit from `default`, then global CLI/env)."""

    rpm: int | None = None
    burst: int | None = None
    daily_tokens: int | None = None
    daily_budget_usd: float | None = None
    allowed_models: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rpm": self.rpm,
            "burst": self.burst,
            "daily_tokens": self.daily_tokens,
            "daily_budget_usd": self.daily_budget_usd,
            "allowed_models": list(self.allowed_models) if self.allowed_models is not None else None,
        }


@dataclass
class ResolvedTenantPolicy:
    """Effective resolved governance policy for a specific tenant."""

    rpm: int = 0
    burst: int = 0
    daily_tokens: int = 0
    daily_budget_usd: float = 0.0
    allowed_models: list[str] = field(default_factory=list)

    def is_model_allowed(self, model: str) -> bool:
        if not self.allowed_models:
            return True
        for pat in self.allowed_models:
            if pat == "*":
                return True
            if pat.endswith("*"):
                if model.startswith(pat[:-1]):
                    return True
            elif pat == model:
                return True
        return False


@dataclass
class ModelPricingOverride:
    """Per-model custom USD input token pricing rates (per 1M tokens) in `--policy-file`."""

    input_per_million_usd: float
    cached_input_per_million_usd: float
    cache_write_per_million_usd: float

    def to_dict(self) -> dict[str, float]:
        return {
            "input_per_million_usd": self.input_per_million_usd,
            "cached_input_per_million_usd": self.cached_input_per_million_usd,
            "cache_write_per_million_usd": self.cache_write_per_million_usd,
        }

    def compute_cost_and_savings(self, cached_tokens: int, prefill_tokens: int) -> tuple[float, float]:
        total = max(0, int(cached_tokens)) + max(0, int(prefill_tokens))
        uncached = (total / 1_000_000.0) * self.input_per_million_usd
        actual = (
            (max(0, int(cached_tokens)) / 1_000_000.0) * self.cached_input_per_million_usd
            + (max(0, int(prefill_tokens)) / 1_000_000.0) * self.cache_write_per_million_usd
        )
        return actual, max(0.0, uncached - actual)


@dataclass
class PolicyConfig:
    """JSON-backed multi-tenant policy configuration (`default` + per-tenant overrides + `model_pricing`)."""

    default: TenantPolicy = field(default_factory=TenantPolicy)
    tenants: dict[str, TenantPolicy] = field(default_factory=dict)
    model_pricing: dict[str, ModelPricingOverride] = field(default_factory=dict)

    @staticmethod
    def _parse_tier(raw: Any, ctx: str) -> TenantPolicy:
        if not isinstance(raw, dict):
            raise ValueError(f"policy `{ctx}` must be a JSON object")
        tier = TenantPolicy()
        if "rpm" in raw:
            val = raw["rpm"]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"policy `{ctx}.rpm` must be a non-negative integer")
            tier.rpm = int(val)
        if "burst" in raw:
            val = raw["burst"]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"policy `{ctx}.burst` must be a non-negative integer")
            tier.burst = int(val)
        if "daily_tokens" in raw:
            val = raw["daily_tokens"]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"policy `{ctx}.daily_tokens` must be a non-negative integer")
            tier.daily_tokens = int(val)
        if "daily_budget_usd" in raw:
            val = raw["daily_budget_usd"]
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise ValueError(
                    f"policy `{ctx}.daily_budget_usd` must be a finite non-negative number"
                )
            tier.daily_budget_usd = float(val)
        if "allowed_models" in raw:
            val = raw["allowed_models"]
            if not isinstance(val, list):
                raise ValueError(f"policy `{ctx}.allowed_models` must be a list of strings")
            models: list[str] = []
            for item in val:
                if not isinstance(item, str):
                    raise ValueError(f"policy `{ctx}.allowed_models` entries must be strings")
                trimmed = item.strip()
                if trimmed:
                    models.append(trimmed)
            tier.allowed_models = models
        return tier

    @staticmethod
    def _parse_model_pricing(raw: Any, ctx: str) -> ModelPricingOverride:
        if not isinstance(raw, dict):
            raise ValueError(f"policy `{ctx}` must be a JSON object")

        def _nonneg_float(val: Any, field_name: str) -> float:
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise ValueError(f"policy `{ctx}.{field_name}` must be a finite non-negative number")
            return float(val)

        if "input_per_million_usd" not in raw:
            raise ValueError(f"policy `{ctx}.input_per_million_usd` is required")
        inp = _nonneg_float(raw["input_per_million_usd"], "input_per_million_usd")
        cached = (
            _nonneg_float(raw["cached_input_per_million_usd"], "cached_input_per_million_usd")
            if "cached_input_per_million_usd" in raw
            else inp * 0.1
        )
        write = (
            _nonneg_float(raw["cache_write_per_million_usd"], "cache_write_per_million_usd")
            if "cache_write_per_million_usd" in raw
            else inp
        )
        return ModelPricingOverride(
            input_per_million_usd=inp,
            cached_input_per_million_usd=cached,
            cache_write_per_million_usd=write,
        )

    @classmethod
    def from_dict(cls, data: Any) -> PolicyConfig:
        if not isinstance(data, dict):
            raise ValueError("policy file root must be a JSON object")
        default = cls._parse_tier(data["default"], "default") if "default" in data else TenantPolicy()
        tenants: dict[str, TenantPolicy] = {}
        if "tenants" in data:
            raw_tenants = data["tenants"]
            if not isinstance(raw_tenants, dict):
                raise ValueError("policy `tenants` must be a JSON object mapping tenant IDs to tiers")
            for tid, tval in raw_tenants.items():
                tenants[str(tid)] = cls._parse_tier(tval, f"tenants.{tid}")
        model_pricing: dict[str, ModelPricingOverride] = {}
        if "model_pricing" in data:
            raw_mp = data["model_pricing"]
            if not isinstance(raw_mp, dict):
                raise ValueError(
                    "policy `model_pricing` must be a JSON object mapping model patterns to rates"
                )
            for pat, rval in raw_mp.items():
                trimmed = str(pat).strip()
                if trimmed:
                    model_pricing[trimmed] = cls._parse_model_pricing(
                        rval, f"model_pricing.{trimmed}"
                    )
        return cls(default=default, tenants=tenants, model_pricing=model_pricing)

    def resolve_model_pricing(self, model: str) -> ModelPricingOverride | None:
        if model in self.model_pricing:
            return self.model_pricing[model]
        best_len = -1
        best_rate: ModelPricingOverride | None = None
        for pat, rate in self.model_pricing.items():
            if pat == "*":
                if best_len < 0:
                    best_len = 0
                    best_rate = rate
            elif pat.endswith("*"):
                prefix = pat[:-1]
                if model.startswith(prefix) and len(prefix) > best_len:
                    best_len = len(prefix)
                    best_rate = rate
        return best_rate

    @classmethod
    def from_json_file(cls, path: str) -> PolicyConfig:
        if not os.path.isfile(path):
            raise ValueError(f"policy file not found: {path!r}")
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"failed to parse policy file {path!r}: {exc}") from exc
        return cls.from_dict(data)

    def resolve(
        self,
        tenant: str,
        fallback_rpm: int = 0,
        fallback_burst: int = 0,
        fallback_daily_tokens: int = 0,
        fallback_daily_budget_usd: float = 0.0,
    ) -> ResolvedTenantPolicy:
        tier = self.tenants.get(tenant)
        rpm = (
            tier.rpm
            if (tier is not None and tier.rpm is not None)
            else (self.default.rpm if self.default.rpm is not None else fallback_rpm)
        )
        burst = (
            tier.burst
            if (tier is not None and tier.burst is not None)
            else (self.default.burst if self.default.burst is not None else fallback_burst)
        )
        daily_tokens = (
            tier.daily_tokens
            if (tier is not None and tier.daily_tokens is not None)
            else (
                self.default.daily_tokens
                if self.default.daily_tokens is not None
                else fallback_daily_tokens
            )
        )
        daily_budget_usd = (
            tier.daily_budget_usd
            if (tier is not None and tier.daily_budget_usd is not None)
            else (
                self.default.daily_budget_usd
                if self.default.daily_budget_usd is not None
                else fallback_daily_budget_usd
            )
        )
        if tier is not None and tier.allowed_models is not None:
            allowed_models = list(tier.allowed_models)
        elif self.default.allowed_models is not None:
            allowed_models = list(self.default.allowed_models)
        else:
            allowed_models = []
        return ResolvedTenantPolicy(
            rpm=int(rpm),
            burst=int(burst),
            daily_tokens=int(daily_tokens),
            daily_budget_usd=float(daily_budget_usd),
            allowed_models=allowed_models,
        )


class _TenantRateLimiter:
    """Thread-safe per-tenant continuous token-bucket rate limiter."""

    def __init__(self, rpm: int = 0, burst: int = 0) -> None:
        self.rpm = int(rpm)
        self.burst = int(burst)
        self._buckets: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def check(
        self, tenant: str, *, rpm: int | None = None, burst: int | None = None
    ) -> tuple[bool, int, int]:
        """Return `(allowed, remaining_or_0, retry_after_seconds)`."""
        eff_rpm = int(self.rpm if rpm is None else rpm)
        eff_burst = int(self.burst if burst is None else burst)
        cap = float(max(1, eff_burst if eff_burst > 0 else eff_rpm))
        rate_per_sec = float(eff_rpm) / 60.0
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
    """Thread-safe per-tenant rolling UTC-day token & USD cost/savings tracker with optional disk persistence."""

    def __init__(self, daily_limit: int = 0, state_file: str | None = None) -> None:
        self.daily_limit = int(daily_limit)
        self.state_file = state_file
        self._day_epoch = int(time.time()) // 86_400
        self._usage: dict[str, int] = {}
        self._cost_usd: dict[str, float] = {}
        self._savings_usd: dict[str, float] = {}
        self._lock = threading.Lock()
        if self.state_file and os.path.isfile(self.state_file):
            try:
                with open(self.state_file, encoding="utf-8") as fh:
                    parsed = json.load(fh)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"invalid JSON in state file {self.state_file!r}: {exc}") from exc
            if isinstance(parsed, dict) and parsed.get("day_epoch") == self._day_epoch:
                saved = parsed.get("tenant_tokens_today")
                if isinstance(saved, dict):
                    for tenant, val in saved.items():
                        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                            if len(self._usage) < 4096:
                                self._usage[str(tenant)] = int(val)
                saved_cost = parsed.get("tenant_cost_usd_today")
                if isinstance(saved_cost, dict):
                    for tenant, val in saved_cost.items():
                        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
                            if len(self._cost_usd) < 4096:
                                self._cost_usd[str(tenant)] = round(float(val), 6)
                saved_sav = parsed.get("tenant_savings_usd_today")
                if isinstance(saved_sav, dict):
                    for tenant, val in saved_sav.items():
                        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
                            if len(self._savings_usd) < 4096:
                                self._savings_usd[str(tenant)] = round(float(val), 6)

    def full_snapshot(
        self,
    ) -> tuple[int, dict[str, int], dict[str, float], dict[str, float]]:
        today = int(time.time()) // 86_400
        with self._lock:
            if today != self._day_epoch:
                return today, {}, {}, {}
            return (
                self._day_epoch,
                dict(self._usage),
                dict(self._cost_usd),
                dict(self._savings_usd),
            )

    def _persist_locked(self) -> None:
        if not self.state_file:
            return
        parent = os.path.dirname(self.state_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "version": 2,
            "day_epoch": self._day_epoch,
            "tenant_tokens_today": self._usage,
            "tenant_cost_usd_today": self._cost_usd,
            "tenant_savings_usd_today": self._savings_usd,
        }
        raw = json.dumps(payload).encode("utf-8")
        tmp_path = f"{self.state_file}.tmp.{os.getpid()}"
        try:
            with open(tmp_path, "wb") as fh:
                fh.write(raw)
            os.replace(tmp_path, self.state_file)
        except OSError:
            try:
                with open(self.state_file, "wb") as fh:
                    fh.write(raw)
            except OSError:
                pass
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass

    def persist(self) -> None:
        with self._lock:
            self._persist_locked()

    def _rollover_locked(self) -> tuple[int, bool]:
        now_s = int(time.time())
        today = now_s // 86_400
        secs_left = max(1, 86_400 - (now_s % 86_400))
        if today != self._day_epoch:
            self._day_epoch = today
            self._usage.clear()
            self._cost_usd.clear()
            self._savings_usd.clear()
            return secs_left, True
        return secs_left, False

    def try_consume_usage(
        self,
        tenant: str,
        tokens: int,
        *,
        daily_token_limit: int,
        cost_delta: float,
        savings_delta: float,
        daily_budget_usd: float,
    ) -> tuple[str, dict[str, Any]]:
        """Atomically enforce optional token quota + USD budget cap and record cost/savings."""
        with self._lock:
            secs_left, rolled = self._rollover_locked()
            cur_tokens = self._usage.get(tenant, 0)
            nxt_tokens = cur_tokens + max(0, int(tokens))
            if daily_token_limit > 0 and nxt_tokens > daily_token_limit:
                return "token_quota", {
                    "used": cur_tokens,
                    "retry_after": secs_left,
                    "rolled": rolled,
                }
            cur_cost = self._cost_usd.get(tenant, 0.0)
            nxt_cost = round(cur_cost + max(0.0, float(cost_delta)), 6)
            if daily_budget_usd > 0.0 and nxt_cost > daily_budget_usd + 1e-9:
                return "budget_cap", {
                    "spent_usd": cur_cost,
                    "retry_after": secs_left,
                    "rolled": rolled,
                }
            cur_sav = self._savings_usd.get(tenant, 0.0)
            nxt_sav = round(cur_sav + max(0.0, float(savings_delta)), 6)
            if daily_token_limit > 0 and (len(self._usage) < 4096 or tenant in self._usage):
                self._usage[tenant] = nxt_tokens
            if len(self._cost_usd) < 4096 or tenant in self._cost_usd:
                self._cost_usd[tenant] = nxt_cost
                self._savings_usd[tenant] = nxt_sav
            self._persist_locked()
            return "ok", {
                "tokens_used": nxt_tokens if daily_token_limit > 0 else cur_tokens,
                "tokens_remaining": max(0, daily_token_limit - nxt_tokens),
                "cost_used_usd": nxt_cost,
                "savings_used_usd": nxt_sav,
                "budget_remaining_usd": (
                    round(max(0.0, daily_budget_usd - nxt_cost), 6)
                    if daily_budget_usd > 0.0
                    else 0.0
                ),
                "rolled": rolled,
            }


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
    tenant_daily_budget_usd: float = 0.0
    pricing_profile: str = "vllm"
    cors_allow_origin: str | None = None
    policy_file: str | None = None
    policy_watch_interval_s: float = 0.0
    state_file: str | None = None
    audit_log_path: str | None = None
    webhook_url: str | None = None
    webhook_secret: str | None = None
    debug_requests: bool = False
    auto_diff_heal: bool = True
    compact_tool_chars: int = 0
    compact_above_tokens: int = 0
    prefix_affinity_queue: bool = False
    fallback_upstream: str | None = None
    spillover_above_tokens: int = 0
    fallback_model: str | None = None
    inject_stream_usage: bool = False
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
        env_debug = os.environ.get("CTXIR_DEBUG_REQUESTS", "").strip().lower() in ("1", "true", "yes")
        env_no_diff = os.environ.get("CTXIR_NO_AUTO_DIFF_HEAL", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        env_compact_tools = int(os.environ.get("CTXIR_COMPACT_TOOL_CHARS") or "0")
        env_compact_above = int(os.environ.get("CTXIR_COMPACT_ABOVE_TOKENS") or "0")
        env_prefix_queue = os.environ.get("CTXIR_PREFIX_AFFINITY_QUEUE", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        env_fallback_up = (os.environ.get("CTXIR_FALLBACK_UPSTREAM") or "").strip() or None
        env_spillover_toks = int(os.environ.get("CTXIR_SPILLOVER_ABOVE_TOKENS") or "0")
        env_fallback_model = (os.environ.get("CTXIR_FALLBACK_MODEL") or "").strip() or None
        env_inject_usage = os.environ.get("CTXIR_INJECT_STREAM_USAGE", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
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
            "tenant_daily_budget_usd": float(
                os.environ.get("CTXIR_TENANT_DAILY_BUDGET_USD") or "0"
            ),
            "pricing_profile": (os.environ.get("CTXIR_PRICING_PROFILE") or "vllm").strip()
            or "vllm",
            "cors_allow_origin": (
                (os.environ.get("CTXIR_CORS_ORIGIN") or "").replace("\r", "").replace("\n", "").strip()
                or None
            ),
            "policy_file": (os.environ.get("CTXIR_POLICY_FILE") or "").strip() or None,
            "policy_watch_interval_s": float(
                os.environ.get("CTXIR_POLICY_WATCH_INTERVAL_S") or "0"
            ),
            "state_file": (os.environ.get("CTXIR_STATE_FILE") or "").strip() or None,
            "audit_log_path": (os.environ.get("CTXIR_AUDIT_LOG") or "").strip() or None,
            "webhook_url": (os.environ.get("CTXIR_WEBHOOK_URL") or "").strip() or None,
            "webhook_secret": (os.environ.get("CTXIR_WEBHOOK_SECRET") or "").strip() or None,
            "debug_requests": env_debug,
            "auto_diff_heal": not env_no_diff,
            "compact_tool_chars": env_compact_tools,
            "compact_above_tokens": env_compact_above,
            "prefix_affinity_queue": env_prefix_queue,
            "fallback_upstream": env_fallback_up,
            "spillover_above_tokens": env_spillover_toks,
            "fallback_model": env_fallback_model,
            "inject_stream_usage": env_inject_usage,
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
    budget_exceeded_requests: int = 0
    policy_denied_requests: int = 0
    policy_reloads: int = 0
    policy_reload_errors: int = 0
    otlp_spans_exported: int = 0
    otlp_export_errors: int = 0
    webhooks_delivered: int = 0
    webhook_errors: int = 0
    audit_events_written: int = 0
    upstream_usage_responses: int = 0
    upstream_prompt_tokens_total: int = 0
    upstream_cached_tokens_total: int = 0
    _upstream_cache_reported_prompt_tokens: int = 0
    real_upstream_cost_usd_today: float = 0.0
    real_upstream_savings_usd_today: float = 0.0
    diff_healed_lines_total: int = 0
    compacted_tool_outputs_total: int = 0
    compacted_chars_saved_total: int = 0
    prefix_queue_reordered_total: int = 0
    spillover_requests_total: int = 0
    _ttft_sum_ms: float = 0.0
    _ttft_count: int = 0
    _sim_hit_sum: float = 0.0
    _sim_hit_count: int = 0
    _unique_prefixes: set[str] = field(default_factory=set)
    _protocol_counts: dict[str, int] = field(default_factory=dict)
    _replica_counts: dict[str, int] = field(default_factory=dict)
    _replica_health: dict[str, bool] = field(default_factory=dict)
    _tenant_tokens_today: dict[str, int] = field(default_factory=dict)
    _tenant_cost_usd_today: dict[str, float] = field(default_factory=dict)
    _tenant_savings_usd_today: dict[str, float] = field(default_factory=dict)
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

    def record_budget_exceeded(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.budget_exceeded_requests += 1

    def record_policy_denied(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.policy_denied_requests += 1

    def record_policy_reloaded(self) -> int:
        with self._lock:
            self.policy_reloads += 1
            return self.policy_reloads

    def record_policy_reload_error(self) -> None:
        with self._lock:
            self.policy_reload_errors += 1

    def record_webhook_delivered(self) -> None:
        with self._lock:
            self.webhooks_delivered += 1

    def record_webhook_error(self) -> None:
        with self._lock:
            self.webhook_errors += 1

    def record_audit_event(self) -> None:
        with self._lock:
            self.audit_events_written += 1

    def record_diff_heal(self, line_count: int) -> None:
        if line_count <= 0:
            return
        with self._lock:
            self.diff_healed_lines_total += int(line_count)

    def record_compaction(self, compacted_tools: int, chars_saved: int) -> None:
        if compacted_tools <= 0:
            return
        with self._lock:
            self.compacted_tool_outputs_total += int(compacted_tools)
            self.compacted_chars_saved_total += int(chars_saved)

    def record_ttft(self, ttft_ms: float) -> None:
        with self._lock:
            self._ttft_sum_ms += float(ttft_ms)
            self._ttft_count += 1

    def record_upstream_usage(
        self,
        prompt_tokens: int,
        cached_tokens: int,
        has_explicit_cache: bool,
        real_cost_usd: float = 0.0,
        real_savings_usd: float = 0.0,
    ) -> None:
        with self._lock:
            self.upstream_usage_responses += 1
            self.upstream_prompt_tokens_total += int(prompt_tokens)
            self.real_upstream_cost_usd_today = round(
                self.real_upstream_cost_usd_today + float(real_cost_usd), 6
            )
            self.real_upstream_savings_usd_today = round(
                self.real_upstream_savings_usd_today + float(real_savings_usd), 6
            )
            if has_explicit_cache:
                self._upstream_cache_reported_prompt_tokens += int(prompt_tokens)
                self.upstream_cached_tokens_total += int(cached_tokens)

    def set_tenant_tokens_today(self, tenant: str, used: int) -> None:
        with self._lock:
            if len(self._tenant_tokens_today) >= 4096 and tenant not in self._tenant_tokens_today:
                return
            self._tenant_tokens_today[tenant] = int(used)

    def set_tenant_cost_today(self, tenant: str, cost_usd: float, savings_usd: float) -> None:
        with self._lock:
            if (
                len(self._tenant_cost_usd_today) >= 4096
                and tenant not in self._tenant_cost_usd_today
            ):
                return
            self._tenant_cost_usd_today[tenant] = round(float(cost_usd), 6)
            self._tenant_savings_usd_today[tenant] = round(float(savings_usd), 6)

    def reset_tenant_tokens_today(self) -> None:
        with self._lock:
            self._tenant_tokens_today.clear()
            self._tenant_cost_usd_today.clear()
            self._tenant_savings_usd_today.clear()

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

    def record_queue_reordered(self) -> None:
        with self._lock:
            self.prefix_queue_reordered_total += 1

    def record_spillover(self) -> None:
        with self._lock:
            self.spillover_requests_total += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_hit = (
                self._sim_hit_sum / self._sim_hit_count if self._sim_hit_count > 0 else 0.0
            )
            real_hit = (
                round(
                    self.upstream_cached_tokens_total
                    / self._upstream_cache_reported_prompt_tokens,
                    6,
                )
                if self._upstream_cache_reported_prompt_tokens > 0
                else None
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
                "budget_exceeded_requests": self.budget_exceeded_requests,
                "policy_denied_requests": self.policy_denied_requests,
                "policy_reloads": self.policy_reloads,
                "policy_reload_errors": self.policy_reload_errors,
                "otlp_spans_exported": self.otlp_spans_exported,
                "otlp_export_errors": self.otlp_export_errors,
                "webhooks_delivered": self.webhooks_delivered,
                "webhook_errors": self.webhook_errors,
                "audit_events_written": self.audit_events_written,
                "avg_simulated_cache_hit_ratio": round(avg_hit, 6),
                "upstream_usage_responses": self.upstream_usage_responses,
                "upstream_prompt_tokens_total": self.upstream_prompt_tokens_total,
                "upstream_cached_tokens_total": self.upstream_cached_tokens_total,
                "real_upstream_cache_hit_ratio": real_hit,
                "real_upstream_cost_usd_today": self.real_upstream_cost_usd_today,
                "real_upstream_savings_usd_today": self.real_upstream_savings_usd_today,
                "diff_healed_lines_total": self.diff_healed_lines_total,
                "compacted_tool_outputs_total": self.compacted_tool_outputs_total,
                "compacted_chars_saved_total": self.compacted_chars_saved_total,
                "prefix_queue_reordered_total": self.prefix_queue_reordered_total,
                "spillover_requests_total": self.spillover_requests_total,
                "avg_ttft_ms": (
                    round(self._ttft_sum_ms / self._ttft_count, 2)
                    if self._ttft_count > 0
                    else 0.0
                ),
                "unique_stable_prefixes": len(self._unique_prefixes),
                "requests_by_protocol": dict(sorted(self._protocol_counts.items())),
                "requests_by_replica": dict(sorted(self._replica_counts.items())),
                "replica_health": dict(sorted(self._replica_health.items())),
                "tenant_tokens_today": dict(sorted(self._tenant_tokens_today.items())),
                "tenant_cost_usd_today": dict(sorted(self._tenant_cost_usd_today.items())),
                "tenant_savings_usd_today": dict(sorted(self._tenant_savings_usd_today.items())),
                "total_estimated_cost_usd_today": round(
                    sum(self._tenant_cost_usd_today.values()), 6
                ),
                "total_estimated_savings_usd_today": round(
                    sum(self._tenant_savings_usd_today.values()), 6
                ),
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
            "# HELP ctxir_proxy_budget_exceeded_requests_total Requests rejected with HTTP 429 by per-tenant daily USD spend cap.",
            "# TYPE ctxir_proxy_budget_exceeded_requests_total counter",
            f"ctxir_proxy_budget_exceeded_requests_total {snap['budget_exceeded_requests']}",
            "# HELP ctxir_proxy_policy_denied_requests_total Requests rejected with HTTP 403 by per-tenant model allowlist policy.",
            "# TYPE ctxir_proxy_policy_denied_requests_total counter",
            f"ctxir_proxy_policy_denied_requests_total {snap['policy_denied_requests']}",
            "# HELP ctxir_proxy_policy_reloads_total Successful live policy file hot-reloads (via admin API or file watch).",
            "# TYPE ctxir_proxy_policy_reloads_total counter",
            f"ctxir_proxy_policy_reloads_total {snap['policy_reloads']}",
            "# HELP ctxir_proxy_policy_reload_errors_total Failed live policy reload attempts (previous policy preserved).",
            "# TYPE ctxir_proxy_policy_reload_errors_total counter",
            f"ctxir_proxy_policy_reload_errors_total {snap['policy_reload_errors']}",
            "# HELP ctxir_proxy_otlp_spans_exported_total OpenTelemetry OTLP/JSON spans successfully pushed to the configured collector.",
            "# TYPE ctxir_proxy_otlp_spans_exported_total counter",
            f"ctxir_proxy_otlp_spans_exported_total {snap['otlp_spans_exported']}",
            "# HELP ctxir_proxy_otlp_export_errors_total Failed OpenTelemetry OTLP/JSON span export attempts.",
            "# TYPE ctxir_proxy_otlp_export_errors_total counter",
            f"ctxir_proxy_otlp_export_errors_total {snap['otlp_export_errors']}",
            "# HELP ctxir_proxy_webhooks_delivered_total Governance webhook events successfully delivered to the configured endpoint.",
            "# TYPE ctxir_proxy_webhooks_delivered_total counter",
            f"ctxir_proxy_webhooks_delivered_total {snap['webhooks_delivered']}",
            "# HELP ctxir_proxy_webhook_errors_total Failed governance webhook delivery attempts.",
            "# TYPE ctxir_proxy_webhook_errors_total counter",
            f"ctxir_proxy_webhook_errors_total {snap['webhook_errors']}",
            "# HELP ctxir_proxy_audit_events_written_total Sanitized governance events appended to the configured JSONL audit log.",
            "# TYPE ctxir_proxy_audit_events_written_total counter",
            f"ctxir_proxy_audit_events_written_total {snap['audit_events_written']}",
            "# HELP ctxir_proxy_avg_simulated_cache_hit_ratio Rolling average simulated KV-cache prefix hit ratio (0.0-1.0).",
            "# TYPE ctxir_proxy_avg_simulated_cache_hit_ratio gauge",
            f"ctxir_proxy_avg_simulated_cache_hit_ratio {snap['avg_simulated_cache_hit_ratio']}",
            "# HELP ctxir_proxy_upstream_usage_responses_total Upstream LLM responses reporting real token usage.",
            "# TYPE ctxir_proxy_upstream_usage_responses_total counter",
            f"ctxir_proxy_upstream_usage_responses_total {snap['upstream_usage_responses']}",
            "# HELP ctxir_proxy_upstream_prompt_tokens_total Real upstream-reported prompt/input tokens.",
            "# TYPE ctxir_proxy_upstream_prompt_tokens_total counter",
            f"ctxir_proxy_upstream_prompt_tokens_total {snap['upstream_prompt_tokens_total']}",
            "# HELP ctxir_proxy_upstream_cached_tokens_total Real upstream-reported KV-cached prompt tokens.",
            "# TYPE ctxir_proxy_upstream_cached_tokens_total counter",
            f"ctxir_proxy_upstream_cached_tokens_total {snap['upstream_cached_tokens_total']}",
            "# HELP ctxir_proxy_real_upstream_cache_hit_ratio Real upstream-reported KV-cache hit ratio (0.0-1.0, 0 when unreported).",
            "# TYPE ctxir_proxy_real_upstream_cache_hit_ratio gauge",
            f"ctxir_proxy_real_upstream_cache_hit_ratio {snap['real_upstream_cache_hit_ratio'] or 0.0}",
            "# HELP ctxir_proxy_real_upstream_cost_usd_today Reconciled USD input cost computed from real upstream-reported token usage.",
            "# TYPE ctxir_proxy_real_upstream_cost_usd_today gauge",
            f"ctxir_proxy_real_upstream_cost_usd_today {snap['real_upstream_cost_usd_today']:.6f}",
            "# HELP ctxir_proxy_real_upstream_savings_usd_today Reconciled USD KV-cache savings computed from real upstream-reported cached tokens.",
            "# TYPE ctxir_proxy_real_upstream_savings_usd_today gauge",
            f"ctxir_proxy_real_upstream_savings_usd_today {snap['real_upstream_savings_usd_today']:.6f}",
            "# HELP ctxir_proxy_diff_healed_lines_total Dynamic system-prompt lines auto-discovered via stateful prefix diffing.",
            "# TYPE ctxir_proxy_diff_healed_lines_total counter",
            f"ctxir_proxy_diff_healed_lines_total {snap['diff_healed_lines_total']}",
            "# HELP ctxir_proxy_compacted_tool_outputs_total Oversized stale tool outputs compacted at prefix-safe checkpoints.",
            "# TYPE ctxir_proxy_compacted_tool_outputs_total counter",
            f"ctxir_proxy_compacted_tool_outputs_total {snap['compacted_tool_outputs_total']}",
            "# HELP ctxir_proxy_compacted_chars_saved_total Characters eliminated by checkpoint-batched tool output compaction.",
            "# TYPE ctxir_proxy_compacted_chars_saved_total counter",
            f"ctxir_proxy_compacted_chars_saved_total {snap['compacted_chars_saved_total']}",
            "# HELP ctxir_proxy_prefix_queue_reordered_total Concurrent requests reordered to coalesce identical KV prefixes.",
            "# TYPE ctxir_proxy_prefix_queue_reordered_total counter",
            f"ctxir_proxy_prefix_queue_reordered_total {snap['prefix_queue_reordered_total']}",
            "# HELP ctxir_proxy_spillover_requests_total Requests spilled over to --fallback-upstream due to context overflow or primary upstream errors.",
            "# TYPE ctxir_proxy_spillover_requests_total counter",
            f"ctxir_proxy_spillover_requests_total {snap['spillover_requests_total']}",
            "# HELP ctxir_proxy_avg_ttft_ms Rolling average measured upstream Time-To-First-Token / first-byte latency in milliseconds.",
            "# TYPE ctxir_proxy_avg_ttft_ms gauge",
            f"ctxir_proxy_avg_ttft_ms {snap['avg_ttft_ms']:.2f}",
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
        lines.append(
            "# HELP ctxir_proxy_total_cost_usd_today Total estimated LLM input cost (USD) across all tenants in the current UTC day."
        )
        lines.append("# TYPE ctxir_proxy_total_cost_usd_today gauge")
        lines.append(
            f"ctxir_proxy_total_cost_usd_today {snap['total_estimated_cost_usd_today']:.6f}"
        )
        lines.append(
            "# HELP ctxir_proxy_total_savings_usd_today Total estimated KV-cache prefix savings (USD) across all tenants in the current UTC day."
        )
        lines.append("# TYPE ctxir_proxy_total_savings_usd_today gauge")
        lines.append(
            f"ctxir_proxy_total_savings_usd_today {snap['total_estimated_savings_usd_today']:.6f}"
        )
        lines.append(
            "# HELP ctxir_proxy_tenant_cost_usd_today Estimated LLM input cost (USD) attributed to each tenant in the current UTC day."
        )
        lines.append("# TYPE ctxir_proxy_tenant_cost_usd_today gauge")
        for tenant, cost in snap["tenant_cost_usd_today"].items():
            safe_t = str(tenant).replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'ctxir_proxy_tenant_cost_usd_today{{tenant="{safe_t}"}} {cost:.6f}')
        lines.append(
            "# HELP ctxir_proxy_tenant_savings_usd_today Estimated KV-cache prefix savings (USD) attributed to each tenant in the current UTC day."
        )
        lines.append("# TYPE ctxir_proxy_tenant_savings_usd_today gauge")
        for tenant, saved in snap["tenant_savings_usd_today"].items():
            safe_t = str(tenant).replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'ctxir_proxy_tenant_savings_usd_today{{tenant="{safe_t}"}} {saved:.6f}')
        return "\n".join(lines) + "\n"


def _detect_route_protocol(path: str) -> str | None:
    """Identify supported LLM wire protocols from an incoming HTTP request path."""
    clean = path.split("?", 1)[0].rstrip("/")
    if clean.endswith("/chat/completions"):
        return "openai"
    if clean.endswith("/api/chat"):
        return "ollama"
    if clean.endswith("/responses"):
        return "openai_responses"
    if clean.endswith("/messages"):
        return "anthropic"
    return None


def _canonicalize_json_keys(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _canonicalize_json_keys(val[k]) for k in sorted(val.keys(), key=str)}
    if isinstance(val, list):
        return [_canonicalize_json_keys(item) for item in val]
    return val


def _canonicalize_raw_tools_preserving_fields(raw_tools: list[Any]) -> list[Any]:
    by_name: dict[str, Any] = {}
    unnamed: list[Any] = []
    for raw in raw_tools:
        if not isinstance(raw, dict):
            unnamed.append(raw)
            continue
        if raw.get("type") == "function" and isinstance(raw.get("function"), dict):
            cloned = dict(raw)
            fn_clone = dict(raw["function"])
            name = str(fn_clone.get("name") or "")
            if "parameters" in fn_clone:
                fn_clone["parameters"] = _canonicalize_json_keys(fn_clone["parameters"])
            cloned["function"] = fn_clone
            if name:
                by_name[name] = cloned
            else:
                unnamed.append(cloned)
        else:
            cloned = dict(raw)
            name = str(cloned.get("name") or "")
            for key in ("input_schema", "inputSchema", "parameters"):
                if key in cloned:
                    cloned[key] = _canonicalize_json_keys(cloned[key])
            if name:
                by_name[name] = cloned
            else:
                unnamed.append(cloned)
    return [by_name[k] for k in sorted(by_name.keys())] + unnamed


def _heal_chat_messages_losslessly(
    raw_msgs: list[Any],
    extract_volatile: bool,
    *,
    diff_healer: Any = None,
    compact_tool_chars: int = 0,
    compact_above_tokens: int = 0,
) -> tuple[list[Any], list[Any], list[str], int, int, int]:
    from ctxir.adapters import _split_volatile_lines
    from ctxir.prefix_healer import compact_tool_outputs_checkpoint, estimate_messages_tokens

    raw_est_tokens = estimate_messages_tokens(raw_msgs) if compact_above_tokens > 0 else 0
    if compact_above_tokens > 0:
        eff_compact_chars = (
            (compact_tool_chars if compact_tool_chars > 0 else 600)
            if raw_est_tokens > compact_above_tokens
            else 0
        )
    else:
        eff_compact_chars = compact_tool_chars

    healed: list[Any] = []
    extracted: list[str] = []
    diff_extracted_count = 0
    seen_non_system = False

    for msg in raw_msgs:
        if not isinstance(msg, dict):
            healed.append(msg)
            continue
        role = str(msg.get("role", "user")).lower()
        if role in ("system", "developer") and not seen_non_system:
            if extract_volatile and isinstance(msg.get("content"), str):
                clean, vol = _split_volatile_lines(msg["content"])
                if diff_healer is not None and clean:
                    clean2, dyn = diff_healer.heal_system_text(clean)
                    if dyn:
                        vol = list(vol) + list(dyn)
                        diff_extracted_count += len(dyn)
                        clean = clean2
                if vol:
                    extracted.extend(vol)
                    if clean or len(msg) > 2:
                        cloned = dict(msg)
                        cloned["content"] = clean
                        healed.append(cloned)
                    continue
            healed.append(msg)
        else:
            seen_non_system = True
            # Preserve non-system turns 100% verbatim (tool_calls, reasoning_content, thinking, images, content arrays).
            healed.append(msg)

    compacted_tools = 0
    chars_saved = 0
    if eff_compact_chars > 0:
        healed, compacted_tools, chars_saved = compact_tool_outputs_checkpoint(
            healed, max_tool_chars=eff_compact_chars
        )

    healed_no_ephemeral = list(healed)
    if extracted:
        healed.append(
            {
                "role": "user",
                "content": "[ephemeral id=auto-extracted-ephemeral]\n" + "\n".join(extracted),
            }
        )
    return healed, healed_no_ephemeral, extracted, diff_extracted_count, compacted_tools, chars_saved


def _extract_upstream_usage_from_obj(obj: Any) -> tuple[int, int, bool] | None:
    """Extract `(prompt_tokens, cached_tokens, has_explicit_cache)` from real upstream JSON."""
    if not isinstance(obj, dict):
        return None
    usage = obj.get("usage")
    if not isinstance(usage, dict) and isinstance(obj.get("response"), dict):
        usage = obj["response"].get("usage")
    if not isinstance(usage, dict) and isinstance(obj.get("message"), dict):
        usage = obj["message"].get("usage")
    if isinstance(usage, dict):
        if isinstance(usage.get("prompt_tokens"), int):
            pt = int(usage["prompt_tokens"])
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
                return pt, min(pt, int(details["cached_tokens"])), True
            if isinstance(usage.get("prompt_cache_hit_tokens"), int):
                return pt, min(pt, int(usage["prompt_cache_hit_tokens"])), True
            return pt, 0, False
        if isinstance(usage.get("input_tokens"), int):
            it = int(usage["input_tokens"])
            details = usage.get("input_tokens_details")
            if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
                return it, min(it, int(details["cached_tokens"])), True
            cr = usage.get("cache_read_input_tokens")
            cw = usage.get("cache_creation_input_tokens")
            if isinstance(cr, int) or isinstance(cw, int):
                cr_i = int(cr) if isinstance(cr, int) else 0
                cw_i = int(cw) if isinstance(cw, int) else 0
                total = it + cr_i + cw_i
                return total, min(total, cr_i), True
            return it, 0, False
    if isinstance(obj.get("prompt_eval_count"), int):
        return int(obj["prompt_eval_count"]), 0, False
    return None


def _extract_upstream_usage_from_line(raw_line: bytes) -> tuple[int, int, bool] | None:
    if b"usage" not in raw_line and b"prompt_eval_count" not in raw_line:
        return None
    try:
        text = raw_line.decode("utf-8", errors="ignore").strip()
        if text.startswith("data:"):
            text = text[5:].strip()
        if not text.startswith("{"):
            return None
        return _extract_upstream_usage_from_obj(json.loads(text))
    except Exception:
        return None


def _read_inbound_body(rfile: Any, headers: Any, max_body_bytes: int) -> bytes:
    """Read an HTTP request body supporting both Content-Length and Transfer-Encoding: chunked."""
    te = str(headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        chunks: list[bytes] = []
        total = 0
        while True:
            size_line = rfile.readline()
            if not size_line:
                break
            hex_part = size_line.decode("latin-1").strip().split(";", 1)[0]
            chunk_size = int(hex_part or "0", 16)
            if chunk_size == 0:
                # Consume trailing CRLF / trailer headers
                while True:
                    trailer = rfile.readline()
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            if total + chunk_size > max_body_bytes:
                raise OverflowError("chunked body exceeds max_body_bytes limit")
            data = rfile.read(chunk_size)
            chunks.append(data)
            total += len(data)
            rfile.readline()
        return b"".join(chunks)

    content_length = int(headers.get("Content-Length") or "0")
    if content_length > max_body_bytes:
        raise OverflowError("request body exceeds max_body_bytes limit")
    return rfile.read(content_length) if content_length > 0 else b""


def heal_proxy_payload(
    path: str,
    body: dict[str, Any],
    middleware: ContextMiddleware,
    config: ProxyConfig,
    *,
    diff_healer: Any = None,
    metrics: ProxyMetrics | None = None,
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

    if protocol in ("openai", "ollama"):
        raw_msgs = body.get("messages")
        if not isinstance(raw_msgs, list):
            return body, {}, None
        active_diff = diff_healer if (config.extract_volatile_ephemerals and config.auto_diff_heal) else None
        (
            healed_msgs,
            healed_no_ephemeral,
            extracted_all,
            diff_lines,
            comp_tools,
            comp_chars,
        ) = _heal_chat_messages_losslessly(
            raw_msgs,
            config.extract_volatile_ephemerals,
            diff_healer=active_diff,
            compact_tool_chars=config.compact_tool_chars,
            compact_above_tokens=config.compact_above_tokens,
        )
        norm_msgs = [_coerce_message_dict(m) for m in (healed_no_ephemeral if (diff_lines or comp_tools) else raw_msgs)]
        max_tokens = body.get("max_tokens")
        audit = middleware.prepare(
            norm_msgs,
            tools=tools if isinstance(tools, list) else None,
            model=model,
            provider="openai" if protocol == "openai" else "vllm",
            max_tokens=max_tokens if isinstance(max_tokens, int) else None,
            temperature=temperature if isinstance(temperature, (int, float)) else None,
        )
        if extracted_all and len(extracted_all) > len(audit.extracted_volatile_lines):
            audit = dataclass_replace(audit, extracted_volatile_lines=tuple(extracted_all))
        compiled_payload = audit.compiled.payload
        out = dict(body)
        out["messages"] = healed_msgs
        if isinstance(tools, list) and tools:
            out["tools"] = _canonicalize_raw_tools_preserving_fields(tools)
        if (
            protocol == "openai"
            and config.inject_stream_usage
            and out.get("stream") is True
            and "stream_options" not in out
        ):
            out["stream_options"] = {"include_usage": True}
        if (
            protocol == "openai"
            and config.forward_prompt_cache_key
            and "prompt_cache_key" in compiled_payload
            and "prompt_cache_key" not in out
        ):
            out["prompt_cache_key"] = compiled_payload["prompt_cache_key"]
        extra_out_hdrs = dict(audit.compiled.headers)
        if diff_lines > 0:
            extra_out_hdrs["X-Ctxir-Diff-Healed-Lines"] = str(diff_lines)
            if metrics is not None:
                metrics.record_diff_heal(diff_lines)
        if comp_tools > 0:
            extra_out_hdrs["X-Ctxir-Compacted-Tools"] = str(comp_tools)
            if metrics is not None:
                metrics.record_compaction(comp_tools, comp_chars)
        return out, extra_out_hdrs, audit

    if protocol == "openai_responses":
        if "input" not in body and "instructions" not in body:
            return body, {}, None
        from ctxir.adapters import _split_volatile_lines
        from ctxir.prefix_healer import compact_tool_outputs_checkpoint, estimate_messages_tokens

        active_diff = diff_healer if (config.extract_volatile_ephemerals and config.auto_diff_heal) else None
        raw_inst = body.get("instructions")
        raw_input = body.get("input")
        extracted_all: list[str] = []
        diff_lines = 0
        clean_inst = raw_inst
        if config.extract_volatile_ephemerals and isinstance(raw_inst, str) and raw_inst:
            c_inst, vol = _split_volatile_lines(raw_inst)
            if active_diff is not None and c_inst:
                c_inst2, dyn = active_diff.heal_system_text(c_inst)
                if dyn:
                    vol = list(vol) + list(dyn)
                    diff_lines += len(dyn)
                    c_inst = c_inst2
            if vol:
                extracted_all.extend(vol)
                clean_inst = c_inst

        comp_tools = 0
        comp_chars = 0
        healed_input = raw_input
        if isinstance(raw_input, list):
            raw_for_est: list[Any] = (
                [{"role": "system", "content": raw_inst}] if isinstance(raw_inst, str) and raw_inst else []
            ) + list(raw_input)
            if config.compact_above_tokens > 0:
                eff_compact = (
                    (config.compact_tool_chars if config.compact_tool_chars > 0 else 600)
                    if estimate_messages_tokens(raw_for_est) > config.compact_above_tokens
                    else 0
                )
            else:
                eff_compact = config.compact_tool_chars
            if eff_compact > 0:
                healed_input, comp_tools, comp_chars = compact_tool_outputs_checkpoint(
                    raw_input, max_tool_chars=eff_compact
                )

        norm_msgs = _normalize_responses_input(clean_inst, healed_input)
        max_out = body.get("max_output_tokens")
        audit = middleware.prepare(
            norm_msgs,
            tools=tools if isinstance(tools, list) else None,
            model=model,
            provider="openai_responses",
            max_tokens=max_out if isinstance(max_out, int) else None,
            temperature=temperature if isinstance(temperature, (int, float)) else None,
        )
        if extracted_all and len(extracted_all) > len(audit.extracted_volatile_lines):
            audit = dataclass_replace(audit, extracted_volatile_lines=tuple(extracted_all))
        compiled_payload = audit.compiled.payload
        out = dict(body)
        has_structured_items = isinstance(healed_input, list) and any(
            isinstance(item, dict) and item.get("type") in ("function_call", "function_call_output")
            for item in healed_input
        )
        if has_structured_items and isinstance(healed_input, list):
            wire_in = list(healed_input)
            if audit.extracted_volatile_lines:
                wire_in.append(
                    {
                        "role": "user",
                        "content": "[ephemeral id=auto-extracted-ephemeral]\n"
                        + "\n".join(audit.extracted_volatile_lines),
                    }
                )
            out["input"] = wire_in
            if isinstance(clean_inst, str):
                out["instructions"] = clean_inst
        else:
            compiled_in = list(compiled_payload["input"])
            if extracted_all and not any(
                "[ephemeral id=auto-extracted-ephemeral]" in str(x) for x in compiled_in
            ):
                compiled_in.append(
                    {
                        "role": "user",
                        "content": "[ephemeral id=auto-extracted-ephemeral]\n"
                        + "\n".join(extracted_all),
                    }
                )
            out["input"] = compiled_in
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
        extra_out_hdrs = dict(audit.compiled.headers)
        if diff_lines > 0:
            extra_out_hdrs["X-Ctxir-Diff-Healed-Lines"] = str(diff_lines)
            if metrics is not None:
                metrics.record_diff_heal(diff_lines)
        if comp_tools > 0:
            extra_out_hdrs["X-Ctxir-Compacted-Tools"] = str(comp_tools)
            if metrics is not None:
                metrics.record_compaction(comp_tools, comp_chars)
        return out, extra_out_hdrs, audit

    # Anthropic Messages API (/v1/messages)
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list):
        return body, {}, None
    from ctxir.adapters import _split_volatile_lines
    from ctxir.prefix_healer import compact_tool_outputs_checkpoint, estimate_messages_tokens

    active_diff = diff_healer if (config.extract_volatile_ephemerals and config.auto_diff_heal) else None
    raw_sys = body.get("system")
    extracted_all = []
    diff_lines = 0
    clean_sys = raw_sys
    if config.extract_volatile_ephemerals and raw_sys is not None:
        if isinstance(raw_sys, str) and raw_sys:
            c_sys, vol = _split_volatile_lines(raw_sys)
            if active_diff is not None and c_sys:
                c_sys2, dyn = active_diff.heal_system_text(c_sys)
                if dyn:
                    vol = list(vol) + list(dyn)
                    diff_lines += len(dyn)
                    c_sys = c_sys2
            if vol:
                extracted_all.extend(vol)
                clean_sys = c_sys
        elif isinstance(raw_sys, list):
            sys_parts = [
                str(b.get("text") or "")
                for b in raw_sys
                if isinstance(b, dict) and isinstance(b.get("text"), str)
            ]
            joined_sys = "\n".join(p for p in sys_parts if p)
            if joined_sys:
                c_sys, vol = _split_volatile_lines(joined_sys)
                if active_diff is not None and c_sys:
                    c_sys2, dyn = active_diff.heal_system_text(c_sys)
                    if dyn:
                        vol = list(vol) + list(dyn)
                        diff_lines += len(dyn)
                        c_sys = c_sys2
                if vol:
                    extracted_all.extend(vol)
                    clean_sys = c_sys

    raw_for_est = (
        [{"role": "system", "content": raw_sys}] if raw_sys is not None else []
    ) + list(raw_msgs)
    if config.compact_above_tokens > 0:
        eff_compact = (
            (config.compact_tool_chars if config.compact_tool_chars > 0 else 600)
            if estimate_messages_tokens(raw_for_est) > config.compact_above_tokens
            else 0
        )
    else:
        eff_compact = config.compact_tool_chars
    comp_tools = 0
    comp_chars = 0
    healed_raw_msgs = raw_msgs
    if eff_compact > 0:
        healed_raw_msgs, comp_tools, comp_chars = compact_tool_outputs_checkpoint(
            raw_msgs, max_tool_chars=eff_compact
        )

    norm_msgs = _normalize_anthropic_messages(clean_sys, healed_raw_msgs)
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
    if extracted_all and len(extracted_all) > len(audit.extracted_volatile_lines):
        audit = dataclass_replace(audit, extracted_volatile_lines=tuple(extracted_all))
    compiled_payload = audit.compiled.payload
    out = dict(body)
    has_structured_blocks = any(
        isinstance(m, dict) and isinstance(m.get("content"), list) for m in healed_raw_msgs
    )
    if not has_structured_blocks:
        compiled_msgs = list(compiled_payload["messages"])
        if extracted_all and not any(
            "[ephemeral id=auto-extracted-ephemeral]" in str(m) for m in compiled_msgs
        ):
            compiled_msgs.append(
                {
                    "role": "user",
                    "content": "[ephemeral id=auto-extracted-ephemeral]\n"
                    + "\n".join(extracted_all),
                }
            )
        out["messages"] = compiled_msgs
    else:
        wire_msgs = list(healed_raw_msgs)
        if audit.extracted_volatile_lines:
            wire_msgs.append(
                {
                    "role": "user",
                    "content": "[ephemeral id=auto-extracted-ephemeral]\n"
                    + "\n".join(audit.extracted_volatile_lines),
                }
            )
        out["messages"] = wire_msgs
    if "system" in compiled_payload:
        out["system"] = compiled_payload["system"]
    if isinstance(tools, list) and tools:
        out["tools"] = _canonicalize_raw_tools_preserving_fields(tools)
    extra_out_hdrs = dict(audit.compiled.headers)
    if diff_lines > 0:
        extra_out_hdrs["X-Ctxir-Diff-Healed-Lines"] = str(diff_lines)
        if metrics is not None:
            metrics.record_diff_heal(diff_lines)
    if comp_tools > 0:
        extra_out_hdrs["X-Ctxir-Compacted-Tools"] = str(comp_tools)
        if metrics is not None:
            metrics.record_compaction(comp_tools, comp_chars)
    return out, extra_out_hdrs, audit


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
    tenant: str = "default",
    input_tokens: int = 0,
    est_cost_usd: float = 0.0,
    est_savings_usd: float = 0.0,
    upstream_prompt_tokens: int | None = None,
    upstream_cached_tokens: int | None = None,
    real_upstream_cost_usd: float | None = None,
    real_upstream_savings_usd: float | None = None,
) -> dict[str, Any]:
    raw_trace = stable_prefix_hash or affinity_key or ""
    hex_chars = "".join(c for c in raw_trace if c in "0123456789abcdefABCDEF")[:32]
    trace_id = hex_chars.ljust(32, "0")
    span_id = f"{max(1, span_id_num):016x}"
    attrs: list[dict[str, Any]] = [
        {"key": "ctxir.event", "value": {"stringValue": "proxy_request"}},
        {"key": "ctxir.tenant", "value": {"stringValue": tenant}},
        {"key": "gen_ai.system", "value": {"stringValue": protocol}},
        {"key": "gen_ai.request.model", "value": {"stringValue": model}},
        {"key": "http.route", "value": {"stringValue": route}},
        {"key": "http.response.status_code", "value": {"intValue": str(http_status)}},
        {"key": "ctxir.target_replica", "value": {"stringValue": replica}},
        {"key": "ctxir.auto_healed", "value": {"boolValue": auto_healed}},
        {"key": "ctxir.extracted_volatile_count", "value": {"intValue": str(extracted_count)}},
        {"key": "ctxir.input_tokens", "value": {"intValue": str(int(input_tokens))}},
        {"key": "ctxir.sim_cache_hit_ratio", "value": {"doubleValue": float(sim_cache_hit_ratio)}},
        {"key": "ctxir.est_cost_usd", "value": {"doubleValue": float(est_cost_usd)}},
        {"key": "ctxir.est_savings_usd", "value": {"doubleValue": float(est_savings_usd)}},
    ]
    if upstream_prompt_tokens is not None:
        attrs.append({"key": "ctxir.upstream_prompt_tokens", "value": {"intValue": str(int(upstream_prompt_tokens))}})
    if upstream_cached_tokens is not None:
        attrs.append({"key": "ctxir.upstream_cached_tokens", "value": {"intValue": str(int(upstream_cached_tokens))}})
    if real_upstream_cost_usd is not None:
        attrs.append({"key": "ctxir.real_upstream_cost_usd", "value": {"doubleValue": float(real_upstream_cost_usd)}})
    if real_upstream_savings_usd is not None:
        attrs.append({"key": "ctxir.real_upstream_savings_usd", "value": {"doubleValue": float(real_upstream_savings_usd)}})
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


class _AuditLogger:
    """Thread-safe JSONL compliance audit logger (metadata only; never logs prompts or secrets)."""

    def __init__(self, path: str, service_name: str, metrics: ProxyMetrics) -> None:
        self._path = path
        self._service_name = service_name
        self._metrics = metrics
        self._lock = threading.Lock()
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")

    def write(self, event: str, details: dict[str, Any]) -> None:
        from ctxir import __version__

        record: dict[str, Any] = {
            "timestamp_unix_ms": int(time.time() * 1000),
            "event": event,
            "service": self._service_name,
            "version": __version__,
        }
        record.update(details)
        line = json.dumps(record, separators=(",", ":"))
        with self._lock:
            if self._fh.closed:
                return
            try:
                self._fh.write(line + "\n")
                self._fh.flush()
                self._metrics.record_audit_event()
            except OSError:
                pass

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                try:
                    self._fh.flush()
                except OSError:
                    pass
                self._fh.close()


class _PolicyState:
    """Thread-safe container supporting zero-downtime live policy hot-reload."""

    def __init__(self, initial: PolicyConfig | None) -> None:
        self._policy = initial
        self._lock = threading.Lock()

    def is_loaded(self) -> bool:
        with self._lock:
            return self._policy is not None

    def resolve(
        self,
        tenant: str,
        fallback_rpm: int,
        fallback_burst: int,
        fallback_daily_tokens: int,
        fallback_daily_budget_usd: float = 0.0,
    ) -> ResolvedTenantPolicy:
        with self._lock:
            p = self._policy
        if p is not None:
            return p.resolve(
                tenant,
                fallback_rpm=fallback_rpm,
                fallback_burst=fallback_burst,
                fallback_daily_tokens=fallback_daily_tokens,
                fallback_daily_budget_usd=fallback_daily_budget_usd,
            )
        return ResolvedTenantPolicy(
            rpm=fallback_rpm,
            burst=fallback_burst,
            daily_tokens=fallback_daily_tokens,
            daily_budget_usd=fallback_daily_budget_usd,
            allowed_models=[],
        )

    def swap(self, new_policy: PolicyConfig) -> int:
        with self._lock:
            self._policy = new_policy
            return len(new_policy.tenants)

    def snapshot(self) -> PolicyConfig | None:
        with self._lock:
            return self._policy

    def resolve_model_cost(
        self,
        model: str,
        cached_tokens: int,
        prefill_tokens: int,
        default_cost: float,
        default_savings: float,
    ) -> tuple[float, float]:
        with self._lock:
            p = self._policy
        if p is not None:
            rate = p.resolve_model_pricing(model)
            if rate is not None:
                return rate.compute_cost_and_savings(cached_tokens, prefill_tokens)
        return default_cost, default_savings


def _build_handler_class(
    config: ProxyConfig,
    middleware: ContextMiddleware,
    mw_lock: threading.Lock,
    metrics: ProxyMetrics,
    ssl_context: ssl.SSLContext | None = None,
    otlp_queue: queue.Queue[dict[str, Any] | None] | None = None,
    webhook_queue: queue.Queue[tuple[str, dict[str, Any]] | None] | None = None,
    policy_state: _PolicyState | None = None,
    reload_policy_cb: Any = None,
    rate_limiter: _TenantRateLimiter | None = None,
    daily_quota: _TenantDailyTokenQuota | None = None,
    pricing_profile: str = "vllm",
    audit_logger: _AuditLogger | None = None,
) -> type[BaseHTTPRequestHandler]:
    from ctxir.prefix_healer import PrefixAffinityScheduler, PrefixDiffHealer

    diff_healer = PrefixDiffHealer() if config.auto_diff_heal else None
    prefix_scheduler = PrefixAffinityScheduler() if config.prefix_affinity_queue else None

    def _resolve_policy(tenant: str) -> ResolvedTenantPolicy:
        if policy_state is not None:
            return policy_state.resolve(
                tenant,
                fallback_rpm=config.rate_limit_rpm,
                fallback_burst=config.rate_limit_burst,
                fallback_daily_tokens=config.tenant_daily_tokens,
                fallback_daily_budget_usd=config.tenant_daily_budget_usd,
            )
        return ResolvedTenantPolicy(
            rpm=config.rate_limit_rpm,
            burst=config.rate_limit_burst,
            daily_tokens=config.tenant_daily_tokens,
            daily_budget_usd=config.tenant_daily_budget_usd,
            allowed_models=[],
        )

    def _emit_webhook(event_type: str, data: dict[str, Any]) -> None:
        if webhook_queue is None:
            return
        from ctxir import __version__

        envelope = {
            "event": event_type,
            "timestamp_unix_ms": int(time.time() * 1000),
            "service": config.otlp_service_name,
            "version": __version__,
            "data": data,
        }
        try:
            webhook_queue.put_nowait((event_type, envelope))
        except queue.Full:
            pass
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
            self._queue_acquired = False
            try:
                self._forward_request_inner(method)
            finally:
                if self._queue_acquired and prefix_scheduler is not None:
                    self._queue_acquired = False
                    prefix_scheduler.release()

        def _forward_request_inner(self, method: str) -> None:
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
                    req_compact_chars = envelope.get("compact_tool_chars")
                    req_compact_preview = bool(envelope.get("compact_preview"))
                    req_compact_above = envelope.get("compact_above_tokens")
                except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    self._send_json(400, {"error": f"invalid inspect payload: {exc}"})
                    return
                inspect_cfg = dataclass_replace(config, strict_lint=False)
                if isinstance(req_compact_chars, int) and req_compact_chars >= 0:
                    inspect_cfg = dataclass_replace(inspect_cfg, compact_tool_chars=req_compact_chars)
                elif req_compact_preview and inspect_cfg.compact_tool_chars == 0:
                    inspect_cfg = dataclass_replace(inspect_cfg, compact_tool_chars=400)
                if isinstance(req_compact_above, int) and req_compact_above >= 0:
                    inspect_cfg = dataclass_replace(inspect_cfg, compact_above_tokens=req_compact_above)
                inspect_mw = ContextMiddleware(
                    "openai",
                    "default",
                    anthropic_cache_ttl=inspect_cfg.anthropic_cache_ttl,
                    extract_volatile_ephemerals=inspect_cfg.extract_volatile_ephemerals,
                    strict_lint=False,
                )
                inspect_metrics = ProxyMetrics()
                healed, extra_hdrs, audit = heal_proxy_payload(
                    target_path, body, inspect_mw, inspect_cfg, metrics=inspect_metrics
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
                        "compacted_tools_count": inspect_metrics.compacted_tool_outputs_total,
                        "compacted_chars_saved": inspect_metrics.compacted_chars_saved_total,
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

            if method == "GET" and clean_path in ("/admin/policy", "/admin/tenants"):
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
                    for hk, hv in self._cors_headers().items():
                        self.send_header(hk, hv)
                    self.send_header("WWW-Authenticate", 'Bearer realm="ctxir-proxy"')
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if clean_path == "/admin/policy":
                    pol = policy_state.snapshot() if policy_state else None
                    snap = metrics.snapshot()
                    self._send_json(
                        200,
                        {
                            "policy_loaded": pol is not None,
                            "policy_watch_enabled": bool(
                                config.policy_file and config.policy_watch_interval_s > 0.0
                            ),
                            "pricing_profile": pricing_profile,
                            "policy_reloads": snap["policy_reloads"],
                            "policy_reload_errors": snap["policy_reload_errors"],
                            "global_defaults": {
                                "rpm": config.rate_limit_rpm,
                                "burst": config.rate_limit_burst,
                                "daily_tokens": config.tenant_daily_tokens,
                                "daily_budget_usd": config.tenant_daily_budget_usd,
                            },
                            "default": pol.default.to_dict() if pol is not None else None,
                            "tenants": (
                                {tid: tier.to_dict() for tid, tier in sorted(pol.tenants.items())}
                                if pol is not None
                                else {}
                            ),
                            "model_pricing": (
                                {
                                    pat: rate.to_dict()
                                    for pat, rate in sorted(pol.model_pricing.items())
                                }
                                if pol is not None
                                else {}
                            ),
                        },
                    )
                    return

                utc_day, usage_map, cost_map, savings_map = (
                    daily_quota.full_snapshot()
                    if daily_quota is not None
                    else (int(time.time()) // 86_400, {}, {}, {})
                )
                pol = policy_state.snapshot() if policy_state else None
                all_ids = set(usage_map.keys()) | set(cost_map.keys())
                if pol is not None:
                    all_ids.update(pol.tenants.keys())
                rows: list[dict[str, Any]] = []
                total_cost = 0.0
                total_savings = 0.0
                for tid in sorted(all_ids):
                    resolved = _resolve_policy(tid)
                    used = int(usage_map.get(tid, 0))
                    cost = round(float(cost_map.get(tid, 0.0)), 6)
                    saved = round(float(savings_map.get(tid, 0.0)), 6)
                    total_cost += cost
                    total_savings += saved
                    if resolved.daily_tokens > 0:
                        rem: int | None = max(0, resolved.daily_tokens - used)
                        util: float | None = round(used / resolved.daily_tokens, 4)
                    else:
                        rem = None
                        util = None
                    if resolved.daily_budget_usd > 0.0:
                        b_rem: float | None = round(max(0.0, resolved.daily_budget_usd - cost), 6)
                        b_util: float | None = round(cost / resolved.daily_budget_usd, 4)
                    else:
                        b_rem = None
                        b_util = None
                    rows.append(
                        {
                            "tenant": tid,
                            "tokens_used_today": used,
                            "daily_tokens_limit": resolved.daily_tokens,
                            "tokens_remaining_today": rem,
                            "quota_utilization_ratio": util,
                            "estimated_cost_usd_today": cost,
                            "estimated_savings_usd_today": saved,
                            "daily_budget_usd_limit": resolved.daily_budget_usd,
                            "budget_remaining_usd_today": b_rem,
                            "budget_utilization_ratio": b_util,
                            "rpm_limit": resolved.rpm,
                            "burst_limit": resolved.burst,
                            "allowed_models": resolved.allowed_models,
                        }
                    )
                self._send_json(
                    200,
                    {
                        "utc_day_epoch": utc_day,
                        "state_file_enabled": bool(config.state_file),
                        "tenant_count": len(rows),
                        "total_estimated_cost_usd_today": round(total_cost, 6),
                        "total_estimated_savings_usd_today": round(total_savings, 6),
                        "tenants": rows,
                    },
                )
                return

            if method == "POST" and clean_path == "/admin/policy/reload":
                content_length = int(self.headers.get("Content-Length") or "0")
                if content_length > config.max_body_bytes:
                    self._send_json(413, {"error": "request body exceeds max_body_bytes limit"})
                    return
                if content_length > 0:
                    _ = self.rfile.read(content_length)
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
                    for hk, hv in self._cors_headers().items():
                        self.send_header(hk, hv)
                    self.send_header("WWW-Authenticate", 'Bearer realm="ctxir-proxy"')
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if not config.policy_file or reload_policy_cb is None:
                    self._send_json(
                        400, {"reloaded": False, "error": "no --policy-file configured"}
                    )
                    return
                try:
                    tenants_count, reload_count = reload_policy_cb("admin_api")
                except ValueError as exc:
                    self._send_json(422, {"reloaded": False, "error": str(exc)})
                    return
                self._send_json(
                    200,
                    {
                        "reloaded": True,
                        "tenants_count": tenants_count,
                        "reload_count": reload_count,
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
                        "policy_loaded": policy_state.is_loaded() if policy_state else False,
                        "policy_watch_enabled": bool(
                            config.policy_file and config.policy_watch_interval_s > 0.0
                        ),
                        "state_file_enabled": bool(config.state_file),
                        "audit_log_enabled": audit_logger is not None,
                        "webhook_enabled": webhook_queue is not None,
                        "pricing_profile": pricing_profile,
                        "rate_limit_rpm": config.rate_limit_rpm,
                        "tenant_daily_tokens": config.tenant_daily_tokens,
                        "tenant_daily_budget_usd": config.tenant_daily_budget_usd,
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

            try:
                raw_body = _read_inbound_body(self.rfile, self.headers, config.max_body_bytes)
            except OverflowError as exc:
                metrics.record_error()
                self._send_json(413, {"error": str(exc)})
                return
            except ValueError as exc:
                metrics.record_error()
                self._send_json(400, {"error": f"invalid request body framing: {exc}"})
                return

            if config.proxy_api_key and not _verify_proxy_auth(config.proxy_api_key, self.headers):
                metrics.record_unauthorized()
                if audit_logger is not None:
                    audit_logger.write(
                        "unauthorized",
                        {"method": method, "path": clean_path, "http_status": 401},
                    )
                raw = json.dumps(
                    {"error": "unauthorized: valid X-Ctxir-Api-Key or Bearer token required"}
                ).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                for hk, hv in self._cors_headers().items():
                    self.send_header(hk, hv)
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
            resolved_policy = _resolve_policy(tenant_key)

            ctxir_resp_headers: dict[str, str] = self._cors_headers()
            if (
                rate_limiter is not None
                and resolved_policy.rpm > 0
                and method == "POST"
                and _detect_route_protocol(self.path) is not None
            ):
                allowed, remaining, retry_after = rate_limiter.check(
                    tenant_key, rpm=resolved_policy.rpm, burst=resolved_policy.burst
                )
                if not allowed:
                    metrics.record_rate_limited()
                    _emit_webhook(
                        "rate_limited",
                        {
                            "tenant": tenant_key,
                            "path": clean_path,
                            "rpm_limit": resolved_policy.rpm,
                            "retry_after_seconds": retry_after,
                        },
                    )
                    if audit_logger is not None:
                        audit_logger.write(
                            "rate_limited",
                            {
                                "tenant": tenant_key,
                                "method": method,
                                "path": clean_path,
                                "http_status": 429,
                                "rpm_limit": resolved_policy.rpm,
                                "retry_after_seconds": retry_after,
                            },
                        )
                    raw = json.dumps(
                        {
                            "error": "rate limit exceeded",
                            "tenant": tenant_key,
                            "retry_after_seconds": retry_after,
                        }
                    ).encode("utf-8")
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    for hk, hv in self._cors_headers().items():
                        self.send_header(hk, hv)
                    self.send_header("Retry-After", str(retry_after))
                    self.send_header("X-RateLimit-Limit", str(resolved_policy.rpm))
                    self.send_header("X-RateLimit-Remaining", "0")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                ctxir_resp_headers["X-RateLimit-Limit"] = str(resolved_policy.rpm)
                ctxir_resp_headers["X-RateLimit-Remaining"] = str(remaining)

            audit: MiddlewareAudit | None = None
            eff_cost_usd = 0.0
            eff_savings_usd = 0.0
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
                                self.path,
                                parsed,
                                middleware,
                                config,
                                diff_healer=diff_healer,
                                metrics=metrics,
                            )
                        for rh in ("X-Ctxir-Diff-Healed-Lines", "X-Ctxir-Compacted-Tools"):
                            if rh in extra_hdrs:
                                ctxir_resp_headers[rh] = extra_hdrs.pop(rh)
                    except ValueError as exc:
                        metrics.record_error()
                        self._send_json(422, {"error": str(exc)})
                        return

                    if audit is not None:
                        if not resolved_policy.is_model_allowed(audit.compiled.model):
                            metrics.record_policy_denied()
                            _emit_webhook(
                                "policy_denied",
                                {
                                    "tenant": tenant_key,
                                    "path": clean_path,
                                    "model": audit.compiled.model,
                                    "allowed_models": resolved_policy.allowed_models,
                                },
                            )
                            if audit_logger is not None:
                                audit_logger.write(
                                    "policy_denied",
                                    {
                                        "tenant": tenant_key,
                                        "method": method,
                                        "path": clean_path,
                                        "model": audit.compiled.model,
                                        "http_status": 403,
                                    },
                                )
                            self._send_json(
                                403,
                                {
                                    "error": "model not allowed for tenant policy",
                                    "tenant": tenant_key,
                                    "model": audit.compiled.model,
                                    "allowed_models": resolved_policy.allowed_models,
                                },
                            )
                            return

                        eff_cost_usd, eff_savings_usd = (
                            policy_state.resolve_model_cost(
                                audit.compiled.model,
                                audit.cached_tokens,
                                audit.prefill_tokens,
                                audit.estimated_cost_usd,
                                audit.estimated_savings_usd,
                            )
                            if policy_state is not None
                            else (audit.estimated_cost_usd, audit.estimated_savings_usd)
                        )

                        if daily_quota is not None:
                            req_tokens = int(audit.frame.estimated_tokens())
                            outcome_kind, info = daily_quota.try_consume_usage(
                                tenant_key,
                                req_tokens,
                                daily_token_limit=resolved_policy.daily_tokens,
                                cost_delta=eff_cost_usd,
                                savings_delta=eff_savings_usd,
                                daily_budget_usd=resolved_policy.daily_budget_usd,
                            )
                            if outcome_kind == "token_quota":
                                metrics.record_quota_exceeded()
                                q_used = int(info["used"])
                                q_retry = int(info["retry_after"])
                                _emit_webhook(
                                    "quota_exceeded",
                                    {
                                        "tenant": tenant_key,
                                        "path": clean_path,
                                        "model": audit.compiled.model,
                                        "tokens_used": q_used,
                                        "tokens_requested": req_tokens,
                                        "tokens_limit": resolved_policy.daily_tokens,
                                        "retry_after_seconds": q_retry,
                                    },
                                )
                                if audit_logger is not None:
                                    audit_logger.write(
                                        "quota_exceeded",
                                        {
                                            "tenant": tenant_key,
                                            "method": method,
                                            "path": clean_path,
                                            "model": audit.compiled.model,
                                            "http_status": 429,
                                            "tokens_used": q_used,
                                            "tokens_requested": req_tokens,
                                            "tokens_limit": resolved_policy.daily_tokens,
                                        },
                                    )
                                raw = json.dumps(
                                    {
                                        "error": "tenant daily token quota exceeded",
                                        "tenant": tenant_key,
                                        "tokens_used": q_used,
                                        "tokens_requested": req_tokens,
                                        "tokens_limit": resolved_policy.daily_tokens,
                                        "retry_after_seconds": q_retry,
                                    }
                                ).encode("utf-8")
                                self.send_response(429)
                                self.send_header("Content-Type", "application/json")
                                for hk, hv in self._cors_headers().items():
                                    self.send_header(hk, hv)
                                self.send_header("Retry-After", str(q_retry))
                                self.send_header("X-Ctxir-Tenant-Tokens-Used", str(q_used))
                                self.send_header("X-Ctxir-Tenant-Tokens-Remaining", "0")
                                self.send_header(
                                    "X-Ctxir-Tenant-Tokens-Limit",
                                    str(resolved_policy.daily_tokens),
                                )
                                self.send_header("Content-Length", str(len(raw)))
                                self.send_header("Connection", "close")
                                self.end_headers()
                                self.wfile.write(raw)
                                return
                            if outcome_kind == "budget_cap":
                                metrics.record_budget_exceeded()
                                spent_usd = float(info["spent_usd"])
                                b_retry = int(info["retry_after"])
                                req_cost = round(float(eff_cost_usd), 6)
                                _emit_webhook(
                                    "budget_exceeded",
                                    {
                                        "tenant": tenant_key,
                                        "path": clean_path,
                                        "model": audit.compiled.model,
                                        "cost_used_usd": spent_usd,
                                        "cost_requested_usd": req_cost,
                                        "budget_limit_usd": resolved_policy.daily_budget_usd,
                                        "retry_after_seconds": b_retry,
                                    },
                                )
                                if audit_logger is not None:
                                    audit_logger.write(
                                        "budget_exceeded",
                                        {
                                            "tenant": tenant_key,
                                            "method": method,
                                            "path": clean_path,
                                            "model": audit.compiled.model,
                                            "http_status": 429,
                                            "cost_used_usd": spent_usd,
                                            "cost_requested_usd": req_cost,
                                            "budget_limit_usd": resolved_policy.daily_budget_usd,
                                        },
                                    )
                                raw = json.dumps(
                                    {
                                        "error": "tenant daily USD budget exceeded",
                                        "tenant": tenant_key,
                                        "cost_used_usd": spent_usd,
                                        "cost_requested_usd": req_cost,
                                        "budget_limit_usd": resolved_policy.daily_budget_usd,
                                        "retry_after_seconds": b_retry,
                                    }
                                ).encode("utf-8")
                                self.send_response(429)
                                self.send_header("Content-Type", "application/json")
                                for hk, hv in self._cors_headers().items():
                                    self.send_header(hk, hv)
                                self.send_header("Retry-After", str(b_retry))
                                self.send_header(
                                    "X-Ctxir-Tenant-Budget-Used-Usd", f"{spent_usd:.6f}"
                                )
                                self.send_header(
                                    "X-Ctxir-Tenant-Budget-Remaining-Usd",
                                    f"{max(0.0, resolved_policy.daily_budget_usd - spent_usd):.6f}",
                                )
                                self.send_header(
                                    "X-Ctxir-Tenant-Budget-Limit-Usd",
                                    f"{resolved_policy.daily_budget_usd:.6f}",
                                )
                                self.send_header("Content-Length", str(len(raw)))
                                self.send_header("Connection", "close")
                                self.end_headers()
                                self.wfile.write(raw)
                                return
                            if info["rolled"]:
                                metrics.reset_tenant_tokens_today()
                            if resolved_policy.daily_tokens > 0:
                                metrics.set_tenant_tokens_today(
                                    tenant_key, int(info["tokens_used"])
                                )
                                ctxir_resp_headers["X-Ctxir-Tenant-Tokens-Used"] = str(
                                    info["tokens_used"]
                                )
                                ctxir_resp_headers["X-Ctxir-Tenant-Tokens-Remaining"] = str(
                                    info["tokens_remaining"]
                                )
                                ctxir_resp_headers["X-Ctxir-Tenant-Tokens-Limit"] = str(
                                    resolved_policy.daily_tokens
                                )
                            metrics.set_tenant_cost_today(
                                tenant_key,
                                float(info["cost_used_usd"]),
                                float(info["savings_used_usd"]),
                            )
                            if resolved_policy.daily_budget_usd > 0.0:
                                ctxir_resp_headers["X-Ctxir-Tenant-Budget-Used-Usd"] = (
                                    f"{float(info['cost_used_usd']):.6f}"
                                )
                                ctxir_resp_headers["X-Ctxir-Tenant-Budget-Remaining-Usd"] = (
                                    f"{float(info['budget_remaining_usd']):.6f}"
                                )
                                ctxir_resp_headers["X-Ctxir-Tenant-Budget-Limit-Usd"] = (
                                    f"{resolved_policy.daily_budget_usd:.6f}"
                                )
                        ctxir_resp_headers["X-Ctxir-Est-Cost-Usd"] = f"{eff_cost_usd:.6f}"
                        ctxir_resp_headers["X-Ctxir-Est-Savings-Usd"] = f"{eff_savings_usd:.6f}"
                        outgoing_body = json.dumps(healed_body).encode("utf-8")
                        forward_headers["Content-Type"] = "application/json"
                        for hk, hv in extra_hdrs.items():
                            if hk in ("X-Ctxir-Diff-Healed-Lines", "X-Ctxir-Compacted-Tools"):
                                ctxir_resp_headers[hk] = hv
                                continue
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
                candidate_replicas = list(upstreams)

            spillover_reason: str | None = None
            fallback_url = (config.fallback_upstream or "").strip().rstrip("/") or None
            if (
                fallback_url is not None
                and audit is not None
                and config.spillover_above_tokens > 0
                and audit.frame.estimated_tokens() > config.spillover_above_tokens
            ):
                spillover_reason = "context_overflow"
                candidate_replicas = [fallback_url]
            elif fallback_url is not None:
                candidate_replicas.append(fallback_url)

            def _apply_fallback_model(raw_payload: bytes) -> bytes:
                if not config.fallback_model or not raw_payload:
                    return raw_payload
                try:
                    obj = json.loads(raw_payload.decode("utf-8"))
                    if isinstance(obj, dict):
                        obj["model"] = config.fallback_model
                        return json.dumps(obj).encode("utf-8")
                except Exception:
                    pass
                return raw_payload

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

            if (
                prefix_scheduler is not None
                and method == "POST"
                and _detect_route_protocol(self.path) is not None
            ):
                queue_reordered = prefix_scheduler.acquire(affinity_key or clean_path)
                self._queue_acquired = True
                if queue_reordered:
                    metrics.record_queue_reordered()
                    ctxir_resp_headers["X-Ctxir-Queue-Reordered"] = "true"

            primary_count = (
                0
                if spillover_reason == "context_overflow"
                else (len(candidate_replicas) - 1 if fallback_url is not None else len(candidate_replicas))
            )
            last_connect_exc: Exception | None = None
            for attempt, replica_base in enumerate(candidate_replicas):
                is_fallback_attempt = fallback_url is not None and attempt >= primary_count
                dispatch_body = (
                    _apply_fallback_model(outgoing_body) if is_fallback_attempt else outgoing_body
                )
                target_url = _join_upstream_url(replica_base, self.path)
                req = urllib.request.Request(
                    target_url,
                    data=dispatch_body if method in ("POST", "PUT", "PATCH") else None,
                    headers=forward_headers,
                    method=method,
                )
                try:
                    up_send_t0 = time.perf_counter()
                    with urllib.request.urlopen(
                        req, timeout=config.timeout_s, context=ssl_context
                    ) as upstream:
                        first_byte_recorded = False
                        if not is_stream:
                            metrics.record_ttft((time.perf_counter() - up_send_t0) * 1000.0)
                            first_byte_recorded = True
                        if is_fallback_attempt:
                            reason = spillover_reason or "upstream_error"
                            metrics.record_spillover()
                            ctxir_resp_headers["X-Ctxir-Spillover"] = reason
                        if attempt > 0 and not is_fallback_attempt:
                            metrics.record_failover()
                            _emit_webhook(
                                "replica_failover",
                                {
                                    "tenant": tenant_key,
                                    "path": clean_path,
                                    "selected_replica": replica_base,
                                    "failed_attempt_count": attempt,
                                    "last_error": str(last_connect_exc or ""),
                                },
                            )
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
                        ct_low = upstream_ct.lower()
                        streaming_resp = (
                            is_stream
                            or ("text/event-stream" in ct_low)
                            or ("application/x-ndjson" in ct_low)
                            or ("application/ndjson" in ct_low)
                        )

                        real_usage: tuple[int, int, bool] | None = None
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
                                if not first_byte_recorded:
                                    metrics.record_ttft((time.perf_counter() - up_send_t0) * 1000.0)
                                    first_byte_recorded = True
                                found_u = _extract_upstream_usage_from_line(chunk)
                                if found_u is not None:
                                    real_usage = found_u
                                self.wfile.write(chunk)
                                self.wfile.flush()
                        else:
                            resp_bytes = upstream.read()
                            if resp_bytes.lstrip().startswith(b"{"):
                                try:
                                    real_usage = _extract_upstream_usage_from_obj(
                                        json.loads(resp_bytes.decode("utf-8"))
                                    )
                                    if real_usage is not None:
                                        pt_h, ct_h, hc_h = real_usage
                                        ctxir_resp_headers["X-Ctxir-Upstream-Prompt-Tokens"] = str(pt_h)
                                        if hc_h:
                                            ctxir_resp_headers["X-Ctxir-Upstream-Cached-Tokens"] = str(ct_h)
                                except Exception:
                                    pass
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
                        real_cost_opt: float | None = None
                        real_sav_opt: float | None = None
                        if real_usage is not None:
                            pt, ct, has_cache = real_usage
                            prefill = max(0, pt - ct)
                            _, pm = resolve_pricing_profile(pricing_profile)
                            base_cost = (
                                prefill * pm.input_per_million_usd
                                + ct * pm.cached_input_per_million_usd
                            ) / 1_000_000.0
                            base_sav = (
                                ct
                                * max(
                                    0.0,
                                    pm.input_per_million_usd - pm.cached_input_per_million_usd,
                                )
                            ) / 1_000_000.0
                            model_lbl = audit.compiled.model if audit is not None else "default"
                            if policy_state is not None:
                                real_cost, real_sav = policy_state.resolve_model_cost(
                                    model_lbl, ct, prefill, base_cost, base_sav
                                )
                            else:
                                real_cost, real_sav = base_cost, base_sav
                            real_cost_opt = round(real_cost, 6)
                            real_sav_opt = round(real_sav, 6)
                            metrics.record_upstream_usage(pt, ct, has_cache, real_cost, real_sav)
                        if config.debug_requests:
                            elapsed_ms = max(0, int((time.time_ns() - req_start_ns) // 1_000_000))
                            proto_lbl = _detect_route_protocol(self.path) or "passthrough"
                            model_lbl = audit.compiled.model if audit is not None else "-"
                            healed_lbl = "true" if (audit is not None and audit.extracted_volatile_lines) else "false"
                            vol_cnt = len(audit.extracted_volatile_lines) if audit is not None else 0
                            sys.stderr.write(
                                f"[ctxir-debug] {method} {clean_path} proto={proto_lbl} status={status} "
                                f"model={model_lbl} healed={healed_lbl} volatile={vol_cnt} "
                                f"stream={'true' if streaming_resp else 'false'} ms={elapsed_ms}\n"
                            )
                            sys.stderr.flush()
                        if audit_logger is not None and audit is not None:
                            audit_logger.write(
                                "allowed",
                                {
                                    "tenant": tenant_key,
                                    "method": method,
                                    "path": clean_path,
                                    "protocol": _detect_route_protocol(self.path) or "openai",
                                    "model": audit.compiled.model,
                                    "http_status": int(status),
                                    "input_tokens": int(audit.frame.estimated_tokens()),
                                    "cached_tokens": int(audit.cached_tokens),
                                    "estimated_cost_usd": round(eff_cost_usd, 6),
                                    "estimated_savings_usd": round(eff_savings_usd, 6),
                                    "auto_healed": bool(audit.extracted_volatile_lines),
                                    "target_replica": replica_base,
                                },
                            )
                        if otlp_queue is not None and audit is not None:
                            try:
                                otlp_queue.put_nowait(
                                    {
                                        "start_ns": req_start_ns,
                                        "end_ns": time.time_ns(),
                                        "tenant": tenant_key,
                                        "protocol": _detect_route_protocol(self.path) or "openai",
                                        "model": audit.compiled.model,
                                        "route": clean_path,
                                        "replica": replica_base,
                                        "auto_healed": bool(audit.extracted_volatile_lines),
                                        "extracted_count": len(audit.extracted_volatile_lines),
                                        "input_tokens": int(audit.frame.estimated_tokens()),
                                        "sim_cache_hit_ratio": audit.simulated_cache_hit_ratio,
                                        "est_cost_usd": round(eff_cost_usd, 6),
                                        "est_savings_usd": round(eff_savings_usd, 6),
                                        "upstream_prompt_tokens": real_usage[0] if real_usage else None,
                                        "upstream_cached_tokens": (
                                            real_usage[1] if (real_usage and real_usage[2]) else None
                                        ),
                                        "real_upstream_cost_usd": real_cost_opt,
                                        "real_upstream_savings_usd": real_sav_opt,
                                        "stable_prefix_hash": audit.frame.stable_prefix_hash(),
                                        "affinity_key": affinity_key,
                                        "http_status": int(status),
                                    }
                                )
                            except queue.Full:
                                pass
                        return
                except urllib.error.HTTPError as exc:
                    if (
                        exc.code in (502, 503, 504)
                        and attempt + 1 < len(candidate_replicas)
                    ):
                        last_connect_exc = exc
                        continue
                    if is_fallback_attempt:
                        metrics.record_spillover()
                        ctxir_resp_headers["X-Ctxir-Spillover"] = spillover_reason or "upstream_error"
                    if attempt > 0 and not is_fallback_attempt:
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
        self._pricing_profile, pricing_model = resolve_pricing_profile(self.config.pricing_profile)
        self.middleware = middleware or ContextMiddleware(
            "openai",
            "default",
            anthropic_cache_ttl=self.config.anthropic_cache_ttl,
            extract_volatile_ephemerals=self.config.extract_volatile_ephemerals,
            strict_lint=self.config.strict_lint,
            pricing=pricing_model,
            kv_capacity_tokens=self.config.kv_capacity_tokens,
            trace_recorder=self.config.trace_recorder,
        )
        self.metrics = ProxyMetrics()
        self.metrics.init_replicas(self.config.effective_upstreams())
        self._ssl_context = _build_ssl_context(self.config.ca_cert_path)
        initial_policy = (
            PolicyConfig.from_json_file(self.config.policy_file)
            if self.config.policy_file
            else None
        )
        self._policy_state = _PolicyState(initial_policy)
        self._last_policy_bytes: bytes = b""
        if self.config.policy_file and os.path.isfile(self.config.policy_file):
            try:
                with open(self.config.policy_file, "rb") as fh:
                    self._last_policy_bytes = fh.read()
            except OSError:
                self._last_policy_bytes = b""
        self._otlp_queue: queue.Queue[dict[str, Any] | None] | None = (
            queue.Queue(maxsize=1024) if self.config.otlp_endpoint else None
        )
        self._otlp_thread: threading.Thread | None = None
        self._otlp_span_seq = 0
        self._webhook_queue: queue.Queue[tuple[str, dict[str, Any]] | None] | None = (
            queue.Queue(maxsize=1024) if self.config.webhook_url else None
        )
        self._webhook_thread: threading.Thread | None = None
        self._rate_limiter = _TenantRateLimiter(
            self.config.rate_limit_rpm, self.config.rate_limit_burst
        )
        self._daily_quota = _TenantDailyTokenQuota(
            self.config.tenant_daily_tokens, state_file=self.config.state_file
        )
        _, restored_usage, restored_cost, restored_savings = self._daily_quota.full_snapshot()
        for tenant_id, used_tokens in restored_usage.items():
            self.metrics.set_tenant_tokens_today(tenant_id, used_tokens)
        for tenant_id, cost_val in restored_cost.items():
            self.metrics.set_tenant_cost_today(
                tenant_id, cost_val, restored_savings.get(tenant_id, 0.0)
            )
        self._audit_logger = (
            _AuditLogger(
                self.config.audit_log_path,
                self.config.otlp_service_name,
                self.metrics,
            )
            if self.config.audit_log_path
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
            webhook_queue=self._webhook_queue,
            policy_state=self._policy_state,
            reload_policy_cb=self.reload_policy,
            rate_limiter=self._rate_limiter,
            daily_quota=self._daily_quota,
            pricing_profile=self._pricing_profile,
            audit_logger=self._audit_logger,
        )
        self._httpd = ThreadingHTTPServer((self.config.host, self.config.port), handler_cls)
        self._thread: threading.Thread | None = None
        self._probe_stop = threading.Event()
        self._probe_thread: threading.Thread | None = None
        self._policy_watch_thread: threading.Thread | None = None

    def reload_policy(self, source: str = "admin_api") -> tuple[int, int]:
        """Atomically reload `policy_file` from disk; preserves active policy on validation error."""
        if not self.config.policy_file:
            raise ValueError("no --policy-file configured")
        try:
            new_policy = PolicyConfig.from_json_file(self.config.policy_file)
        except ValueError:
            self.metrics.record_policy_reload_error()
            raise
        tenants_count = self._policy_state.swap(new_policy)
        reload_count = self.metrics.record_policy_reloaded()
        if self._webhook_queue is not None:
            from ctxir import __version__

            envelope = {
                "event": "policy_reloaded",
                "timestamp_unix_ms": int(time.time() * 1000),
                "service": self.config.otlp_service_name,
                "version": __version__,
                "data": {
                    "source": source,
                    "tenants_count": tenants_count,
                    "reload_count": reload_count,
                },
            }
            try:
                self._webhook_queue.put_nowait(("policy_reloaded", envelope))
            except queue.Full:
                pass
        if self._audit_logger is not None:
            self._audit_logger.write(
                "policy_reloaded",
                {
                    "source": source,
                    "tenants_count": tenants_count,
                    "reload_count": reload_count,
                },
            )
        return tenants_count, reload_count

    def _run_policy_watch_loop(self) -> None:
        interval = self.config.policy_watch_interval_s
        path = self.config.policy_file
        if not path or interval <= 0.0:
            return
        while not self._probe_stop.wait(timeout=interval):
            try:
                with open(path, "rb") as fh:
                    cur = fh.read()
            except OSError:
                continue
            if cur != self._last_policy_bytes:
                self._last_policy_bytes = cur
                try:
                    self.reload_policy(source="file_watch")
                except ValueError:
                    pass

    def _start_policy_watcher(self) -> None:
        if (
            self.config.policy_file
            and self.config.policy_watch_interval_s > 0.0
            and self._policy_watch_thread is None
        ):
            self._probe_stop.clear()
            self._policy_watch_thread = threading.Thread(
                target=self._run_policy_watch_loop, daemon=True
            )
            self._policy_watch_thread.start()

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

    def _run_webhook_loop(self) -> None:
        assert self._webhook_queue is not None and self.config.webhook_url
        target_url = self.config.webhook_url.strip()
        while True:
            item = self._webhook_queue.get()
            if item is None:
                break
            event_type, envelope = item
            body_bytes = json.dumps(envelope).encode("utf-8")
            hdrs = {
                "Content-Type": "application/json",
                "X-Ctxir-Event": event_type,
            }
            if self.config.webhook_secret:
                sig = hmac_sha256_hex(self.config.webhook_secret, body_bytes)
                hdrs["X-Ctxir-Signature-256"] = f"sha256={sig}"
            req = urllib.request.Request(
                target_url,
                data=body_bytes,
                headers=hdrs,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5.0, context=self._ssl_context) as resp:
                    if 200 <= int(resp.status) < 300:
                        self.metrics.record_webhook_delivered()
                    else:
                        self.metrics.record_webhook_error()
            except Exception:  # noqa: BLE001
                self.metrics.record_webhook_error()

    def _start_webhook_worker(self) -> None:
        if self._webhook_queue is not None and self._webhook_thread is None:
            self._webhook_thread = threading.Thread(target=self._run_webhook_loop, daemon=True)
            self._webhook_thread.start()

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
        self._start_webhook_worker()
        self._start_prober()
        self._start_policy_watcher()
        if self._thread is None:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Serve synchronously until interrupted."""
        self._start_otlp_worker()
        self._start_webhook_worker()
        self._start_prober()
        self._start_policy_watcher()
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        """Stop the HTTP server, background health prober, policy watcher, OTLP & webhook workers, and persist state."""
        self._probe_stop.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._probe_thread is not None:
            self._probe_thread.join(timeout=5.0)
            self._probe_thread = None
        if self._policy_watch_thread is not None:
            self._policy_watch_thread.join(timeout=5.0)
            self._policy_watch_thread = None
        self._daily_quota.persist()
        if self._audit_logger is not None:
            self._audit_logger.close()
        if self._otlp_queue is not None and self._otlp_thread is not None:
            try:
                self._otlp_queue.put_nowait(None)
            except queue.Full:
                pass
            self._otlp_thread.join(timeout=5.0)
            self._otlp_thread = None
        if self._webhook_queue is not None and self._webhook_thread is not None:
            try:
                self._webhook_queue.put_nowait(None)
            except queue.Full:
                pass
            self._webhook_thread.join(timeout=5.0)
            self._webhook_thread = None

    def __enter__(self) -> CtxirProxyServer:
        return self.start()

    def __exit__(self, *_: Any) -> None:
        self.shutdown()


__all__ = [
    "CtxirProxyServer",
    "ModelPricingOverride",
    "PolicyConfig",
    "ProxyConfig",
    "ProxyMetrics",
    "ResolvedTenantPolicy",
    "TenantPolicy",
    "heal_proxy_payload",
    "hmac_sha256_hex",
    "parse_otlp_headers",
    "resolve_pricing_profile",
]
