//! Standalone native Rust HTTP/HTTPS reverse-proxy sidecar (`ctxir-proxy`).
//!
//! Built on `std::net::TcpListener` / `TcpStream` + optional pure-Rust `rustls` TLS
//! (`tls` feature, enabled by default) + `ctxir-core` + `serde_json` (zero external
//! HTTP server/client frameworks, low RAM footprint, sub-millisecond overhead).
//! Auto-heals `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` over both
//! plaintext HTTP (vLLM/Ollama/SGLang) and HTTPS (OpenAI/Anthropic/DeepSeek/OpenRouter),
//! decodes HTTP/1.1 chunked JSON & SSE responses incrementally, and exposes `/ui`,
//! `/health`, `/metrics`, and `/metrics/prometheus`.

#![recursion_limit = "256"]

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(feature = "tls")]
use rustls::pki_types::ServerName;
#[cfg(feature = "tls")]
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};

use ctxir_core::{
    line_is_volatile, rank_replicas_hrw, CompileOptions, ContextFrame, PrefixCacheSimulator,
    PricingModel, Provider, Role, Stratum, ToolDef,
};
use serde_json::{json, Map, Value};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const DASHBOARD_HTML: &str = include_str!("dashboard.html");
const OPENAPI_JSON: &str = include_str!("openapi.json");
const DASHBOARD_CSP: &str = "default-src 'self' 'unsafe-inline'; connect-src 'self' https://api.github.com; frame-ancestors 'none'";
const CORS_ALLOW_METHODS: &str = "GET, POST, PUT, DELETE, OPTIONS";
const CORS_ALLOW_HEADERS: &str = "Authorization, Content-Type, X-Ctxir-Api-Key, X-Ctxir-Tenant, X-Tenant-Id, x-api-key, anthropic-version, anthropic-beta";
const CORS_EXPOSE_HEADERS: &str = "X-Ctxir-Auto-Healed, X-Ctxir-Extracted-Count, X-Ctxir-Stable-Prefix-Hash, X-Ctxir-Affinity-Key, X-Ctxir-Target-Replica, X-Ctxir-Sim-Cache-Hit, X-Ctxir-Est-Cost-Usd, X-Ctxir-Est-Savings-Usd, X-Ctxir-Upstream-Prompt-Tokens, X-Ctxir-Upstream-Cached-Tokens, X-Ctxir-Compacted-Tools, X-Ctxir-Diff-Healed-Lines, X-Ctxir-Queue-Reordered, X-Ctxir-Spillover, X-RateLimit-Limit, X-RateLimit-Remaining, X-Ctxir-Tenant-Tokens-Used, X-Ctxir-Tenant-Tokens-Remaining, X-Ctxir-Tenant-Tokens-Limit, X-Ctxir-Tenant-Budget-Used-Usd, X-Ctxir-Tenant-Budget-Remaining-Usd, X-Ctxir-Tenant-Budget-Limit-Usd, Retry-After";

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub host: String,
    pub port: u16,
    pub upstream_base_url: String,
    /// Optional multi-replica upstream pool for BLAKE3 Rendezvous (HRW) KV-cache affinity routing.
    /// When empty, falls back to `[upstream_base_url]`.
    pub upstream_base_urls: Vec<String>,
    pub extract_volatile_ephemerals: bool,
    pub strict_lint: bool,
    pub anthropic_cache_ttl: Option<String>,
    pub forward_prompt_cache_key: bool,
    pub kv_capacity_tokens: usize,
    pub max_body_bytes: usize,
    pub timeout_secs: u64,
    /// Optional active background health-check interval in milliseconds (`0` disables probing).
    pub health_check_interval_ms: u64,
    /// HTTP path probed on each upstream replica (e.g. `"/health"`). Empty uses TCP connect only.
    pub health_check_path: String,
    /// Optional path to a PEM-encoded custom CA certificate bundle for internal-PKI HTTPS upstreams.
    pub ca_cert_path: Option<String>,
    /// Optional OpenTelemetry OTLP/JSON HTTP(S) collector endpoint (e.g. `http://127.0.0.1:4318/v1/traces`).
    pub otlp_endpoint: Option<String>,
    /// Service name attached to exported OTLP `resourceSpans` (default: `"ctxir-proxy"`).
    pub otlp_service_name: String,
    /// Optional custom HTTP headers attached to OTLP pushes (e.g. SaaS auth tokens; never logged).
    pub otlp_headers: Vec<(String, String)>,
    /// Optional per-tenant LLM request rate limit in requests/minute (`0` disables rate limiting).
    pub rate_limit_rpm: u32,
    /// Optional token-bucket burst size (`0` defaults to `rate_limit_rpm`).
    pub rate_limit_burst: u32,
    /// Optional inbound proxy bearer/API key (`X-Ctxir-Api-Key` or `Authorization: Bearer ...`; never logged).
    pub proxy_api_key: Option<String>,
    /// Optional per-tenant rolling UTC-day input token quota (`0` disables quota enforcement).
    pub tenant_daily_tokens: u64,
    /// Optional per-tenant rolling UTC-day USD spend cap (`0.0` disables USD budget enforcement).
    pub tenant_daily_budget_usd: f64,
    /// Pricing profile used for simulated cost & KV-cache savings attribution (`"vllm"` | `"openai"` | `"anthropic"`).
    pub pricing_profile: String,
    /// Optional CORS `Access-Control-Allow-Origin` header for browser/IDE extensions (`None` disables CORS).
    pub cors_allow_origin: Option<String>,
    /// Optional path to a JSON file defining per-tenant policy tiers (`rpm`, `burst`, `daily_tokens`, `allowed_models`).
    pub policy_file: Option<String>,
    /// Optional background poll interval in milliseconds to hot-reload `policy_file` on change (`0` disables watching).
    pub policy_watch_interval_ms: u64,
    /// Optional JSON file path to persist rolling UTC-day per-tenant token usage across restarts.
    pub state_file: Option<String>,
    /// Optional JSONL file path for sanitized governance audit logs (never logs prompt text or secrets).
    pub audit_log_path: Option<String>,
    /// Optional HTTP(S) webhook URL for non-blocking signed governance events (`quota_exceeded`, `rate_limited`, `policy_denied`, `replica_failover`, `policy_reloaded`).
    pub webhook_url: Option<String>,
    /// Optional HMAC-SHA256 signing secret for `X-Ctxir-Signature-256: sha256=<hex>` webhook headers (never logged or exposed).
    pub webhook_secret: Option<String>,
    /// Emit sanitized metadata-only request diagnostics to stderr (zero prompt PII or secrets).
    pub debug_requests: bool,
    /// Automatically discover and relocate mutating non-regex dynamic lines inside system prompts via line-diffing.
    pub auto_diff_heal: bool,
    /// When > 0, enable epoch-pinned prefix-safe compaction for stale `role: "tool"` outputs exceeding this char threshold.
    pub compact_tool_chars: usize,
    /// When > 0, only activate epoch tool compaction once raw estimated prompt tokens exceed this watermark (sticky `num_ctx` guard).
    pub compact_above_tokens: usize,
    /// When true, coalesce concurrent local LLM requests sharing the same KV prefix ahead of different-prefix waiters.
    pub prefix_affinity_queue: bool,
    /// Optional cloud/secondary upstream URL for context-overflow or 502/503/504 spillover.
    pub fallback_upstream: Option<String>,
    /// When > 0 and `fallback_upstream` is set, spillover whenever healed prompt exceeds this token threshold.
    pub spillover_above_tokens: usize,
    /// Optional model name override applied when routing via `fallback_upstream`.
    pub fallback_model: Option<String>,
    /// Auto-inject `stream_options: {"include_usage": true}` on streaming OpenAI `/v1/chat/completions` requests.
    pub inject_stream_usage: bool,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_owned(),
            port: 8787,
            upstream_base_url: "http://127.0.0.1:11434".to_owned(),
            upstream_base_urls: Vec::new(),
            extract_volatile_ephemerals: true,
            strict_lint: false,
            anthropic_cache_ttl: None,
            forward_prompt_cache_key: true,
            kv_capacity_tokens: 500_000,
            max_body_bytes: 20 * 1024 * 1024,
            timeout_secs: 120,
            health_check_interval_ms: 0,
            health_check_path: "/health".to_owned(),
            ca_cert_path: None,
            otlp_endpoint: None,
            otlp_service_name: "ctxir-proxy".to_owned(),
            otlp_headers: Vec::new(),
            rate_limit_rpm: 0,
            rate_limit_burst: 0,
            proxy_api_key: None,
            tenant_daily_tokens: 0,
            tenant_daily_budget_usd: 0.0,
            pricing_profile: "vllm".to_owned(),
            cors_allow_origin: None,
            policy_file: None,
            policy_watch_interval_ms: 0,
            state_file: None,
            audit_log_path: None,
            webhook_url: None,
            webhook_secret: None,
            debug_requests: false,
            auto_diff_heal: true,
            compact_tool_chars: 0,
            compact_above_tokens: 0,
            prefix_affinity_queue: false,
            fallback_upstream: None,
            spillover_above_tokens: 0,
            fallback_model: None,
            inject_stream_usage: false,
        }
    }
}

/// Resolve a pricing profile name (`"vllm"`, `"openai"`, or `"anthropic"`) to a [`PricingModel`].
pub fn resolve_pricing_profile(profile: &str) -> Result<(&'static str, PricingModel), String> {
    match profile.trim().to_ascii_lowercase().as_str() {
        "" | "vllm" | "vllm_cluster" => Ok(("vllm", PricingModel::vllm_cluster())),
        "openai" | "openai_like" => Ok(("openai", PricingModel::openai_like())),
        "anthropic" | "anthropic_like" => Ok(("anthropic", PricingModel::anthropic_like())),
        other => Err(format!(
            "invalid pricing_profile `{other}`: expected `vllm`, `openai`, or `anthropic`"
        )),
    }
}

/// Per-tenant governance policy tier (fields omitted inherit from `default`, then global CLI/env defaults).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TenantPolicy {
    pub rpm: Option<u32>,
    pub burst: Option<u32>,
    pub daily_tokens: Option<u64>,
    pub daily_budget_usd: Option<f64>,
    pub allowed_models: Option<Vec<String>>,
}

impl TenantPolicy {
    pub fn to_json(&self) -> Value {
        json!({
            "rpm": self.rpm,
            "burst": self.burst,
            "daily_tokens": self.daily_tokens,
            "daily_budget_usd": self.daily_budget_usd,
            "allowed_models": self.allowed_models,
        })
    }
}

/// Effective resolved policy for a specific tenant on a request.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResolvedTenantPolicy {
    pub rpm: u32,
    pub burst: u32,
    pub daily_tokens: u64,
    pub daily_budget_usd: f64,
    pub allowed_models: Vec<String>,
}

impl ResolvedTenantPolicy {
    /// Returns `true` when `allowed_models` is empty or matches `model` (exact or trailing `*` prefix wildcard).
    pub fn is_model_allowed(&self, model: &str) -> bool {
        if self.allowed_models.is_empty() {
            return true;
        }
        self.allowed_models.iter().any(|pat| {
            if pat == "*" {
                true
            } else if let Some(prefix) = pat.strip_suffix('*') {
                model.starts_with(prefix)
            } else {
                pat == model
            }
        })
    }
}

/// Per-model custom USD input token pricing rates (per 1M tokens) configured in `--policy-file`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelPricingOverride {
    pub input_per_million_usd: f64,
    pub cached_input_per_million_usd: f64,
    pub cache_write_per_million_usd: f64,
}

impl ModelPricingOverride {
    pub fn to_json(&self) -> Value {
        json!({
            "input_per_million_usd": self.input_per_million_usd,
            "cached_input_per_million_usd": self.cached_input_per_million_usd,
            "cache_write_per_million_usd": self.cache_write_per_million_usd,
        })
    }

    /// Compute `(actual_cost_usd, saved_usd)` for a request with `cached_tokens` & `prefill_tokens`.
    pub fn compute_cost_and_savings(&self, cached_tokens: usize, prefill_tokens: usize) -> (f64, f64) {
        let total = cached_tokens + prefill_tokens;
        let uncached = (total as f64 / 1_000_000.0) * self.input_per_million_usd;
        let actual = (cached_tokens as f64 / 1_000_000.0) * self.cached_input_per_million_usd
            + (prefill_tokens as f64 / 1_000_000.0) * self.cache_write_per_million_usd;
        (actual, (uncached - actual).max(0.0))
    }
}

/// JSON-backed multi-tenant policy configuration (`default` + per-tenant overrides + optional `model_pricing`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PolicyConfig {
    pub default: TenantPolicy,
    pub tenants: BTreeMap<String, TenantPolicy>,
    pub model_pricing: BTreeMap<String, ModelPricingOverride>,
}

impl PolicyConfig {
    fn parse_tier(val: &Value, ctx: &str) -> Result<TenantPolicy, String> {
        let Some(obj) = val.as_object() else {
            return Err(format!("policy `{ctx}` must be a JSON object"));
        };
        let mut tier = TenantPolicy::default();
        if let Some(v) = obj.get("rpm") {
            let Some(n) = v.as_u64().and_then(|n| u32::try_from(n).ok()) else {
                return Err(format!("policy `{ctx}.rpm` must be a non-negative u32 integer"));
            };
            tier.rpm = Some(n);
        }
        if let Some(v) = obj.get("burst") {
            let Some(n) = v.as_u64().and_then(|n| u32::try_from(n).ok()) else {
                return Err(format!("policy `{ctx}.burst` must be a non-negative u32 integer"));
            };
            tier.burst = Some(n);
        }
        if let Some(v) = obj.get("daily_tokens") {
            let Some(n) = v.as_u64() else {
                return Err(format!(
                    "policy `{ctx}.daily_tokens` must be a non-negative u64 integer"
                ));
            };
            tier.daily_tokens = Some(n);
        }
        if let Some(v) = obj.get("daily_budget_usd") {
            let Some(f) = v.as_f64() else {
                return Err(format!(
                    "policy `{ctx}.daily_budget_usd` must be a non-negative number"
                ));
            };
            if !f.is_finite() || f < 0.0 {
                return Err(format!(
                    "policy `{ctx}.daily_budget_usd` must be a finite non-negative number"
                ));
            }
            tier.daily_budget_usd = Some(f);
        }
        if let Some(v) = obj.get("allowed_models") {
            let Some(arr) = v.as_array() else {
                return Err(format!(
                    "policy `{ctx}.allowed_models` must be an array of model strings"
                ));
            };
            let mut models = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(format!(
                        "policy `{ctx}.allowed_models` entries must be strings"
                    ));
                };
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    models.push(trimmed.to_owned());
                }
            }
            tier.allowed_models = Some(models);
        }
        Ok(tier)
    }

    fn parse_model_pricing(val: &Value, ctx: &str) -> Result<ModelPricingOverride, String> {
        let Some(obj) = val.as_object() else {
            return Err(format!("policy `{ctx}` must be a JSON object"));
        };
        let Some(input) = obj.get("input_per_million_usd").and_then(|v| v.as_f64()) else {
            return Err(format!(
                "policy `{ctx}.input_per_million_usd` must be a non-negative number"
            ));
        };
        if !input.is_finite() || input < 0.0 {
            return Err(format!(
                "policy `{ctx}.input_per_million_usd` must be a finite non-negative number"
            ));
        }
        let cached = match obj.get("cached_input_per_million_usd") {
            Some(v) => {
                let Some(f) = v.as_f64() else {
                    return Err(format!(
                        "policy `{ctx}.cached_input_per_million_usd` must be a non-negative number"
                    ));
                };
                if !f.is_finite() || f < 0.0 {
                    return Err(format!(
                        "policy `{ctx}.cached_input_per_million_usd` must be a finite non-negative number"
                    ));
                }
                f
            }
            None => input * 0.1,
        };
        let write = match obj.get("cache_write_per_million_usd") {
            Some(v) => {
                let Some(f) = v.as_f64() else {
                    return Err(format!(
                        "policy `{ctx}.cache_write_per_million_usd` must be a non-negative number"
                    ));
                };
                if !f.is_finite() || f < 0.0 {
                    return Err(format!(
                        "policy `{ctx}.cache_write_per_million_usd` must be a finite non-negative number"
                    ));
                }
                f
            }
            None => input,
        };
        Ok(ModelPricingOverride {
            input_per_million_usd: input,
            cached_input_per_million_usd: cached,
            cache_write_per_million_usd: write,
        })
    }

    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let root: Value =
            serde_json::from_str(raw).map_err(|e| format!("invalid policy JSON: {e}"))?;
        let Some(obj) = root.as_object() else {
            return Err("policy file root must be a JSON object".to_owned());
        };
        let default = match obj.get("default") {
            Some(v) => Self::parse_tier(v, "default")?,
            None => TenantPolicy::default(),
        };
        let mut tenants = BTreeMap::new();
        if let Some(t_val) = obj.get("tenants") {
            let Some(t_obj) = t_val.as_object() else {
                return Err("policy `tenants` must be a JSON object mapping tenant IDs to tiers".to_owned());
            };
            for (tenant_id, tier_val) in t_obj {
                let tier = Self::parse_tier(tier_val, &format!("tenants.{tenant_id}"))?;
                tenants.insert(tenant_id.clone(), tier);
            }
        }
        let mut model_pricing = BTreeMap::new();
        if let Some(mp_val) = obj.get("model_pricing") {
            let Some(mp_obj) = mp_val.as_object() else {
                return Err(
                    "policy `model_pricing` must be a JSON object mapping model patterns to pricing rates"
                        .to_owned(),
                );
            };
            for (pat, rate_val) in mp_obj {
                let trimmed = pat.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let rate = Self::parse_model_pricing(rate_val, &format!("model_pricing.{trimmed}"))?;
                model_pricing.insert(trimmed.to_owned(), rate);
            }
        }
        Ok(Self {
            default,
            tenants,
            model_pricing,
        })
    }

    /// Resolve a per-model pricing override (exact match first, then longest trailing-`*` prefix wildcard).
    pub fn resolve_model_pricing(&self, model: &str) -> Option<ModelPricingOverride> {
        if let Some(exact) = self.model_pricing.get(model) {
            return Some(*exact);
        }
        let mut best: Option<(usize, ModelPricingOverride)> = None;
        for (pat, rate) in &self.model_pricing {
            if pat == "*" {
                if best.is_none() {
                    best = Some((0, *rate));
                }
            } else if let Some(prefix) = pat.strip_suffix('*') {
                if model.starts_with(prefix) && best.is_none_or(|(len, _)| prefix.len() > len) {
                    best = Some((prefix.len(), *rate));
                }
            }
        }
        best.map(|(_, r)| r)
    }

    pub fn from_json_file(path: &str) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read policy file `{path}`: {e}"))?;
        Self::from_json_str(&raw)
    }

    pub fn resolve(
        &self,
        tenant: &str,
        fallback_rpm: u32,
        fallback_burst: u32,
        fallback_daily_tokens: u64,
        fallback_daily_budget_usd: f64,
    ) -> ResolvedTenantPolicy {
        let tier = self.tenants.get(tenant);
        let rpm = tier
            .and_then(|t| t.rpm)
            .or(self.default.rpm)
            .unwrap_or(fallback_rpm);
        let burst = tier
            .and_then(|t| t.burst)
            .or(self.default.burst)
            .unwrap_or(fallback_burst);
        let daily_tokens = tier
            .and_then(|t| t.daily_tokens)
            .or(self.default.daily_tokens)
            .unwrap_or(fallback_daily_tokens);
        let daily_budget_usd = tier
            .and_then(|t| t.daily_budget_usd)
            .or(self.default.daily_budget_usd)
            .unwrap_or(fallback_daily_budget_usd);
        let allowed_models = tier
            .and_then(|t| t.allowed_models.clone())
            .or_else(|| self.default.allowed_models.clone())
            .unwrap_or_default();
        ResolvedTenantPolicy {
            rpm,
            burst,
            daily_tokens,
            daily_budget_usd,
            allowed_models,
        }
    }
}

/// Pure-Rust FIPS 180-4 SHA-256 digest (zero external crates).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let (blocks, _) = padded.as_chunks::<64>();
    for block in blocks {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Pure-Rust FIPS 180-4 SHA-256 lowercase hex digest (zero external crates).
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256(data);
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Pure-Rust RFC 2104 HMAC-SHA256 lowercase hex digest (zero external crates).
pub fn hmac_sha256_hex(secret: &[u8], message: &[u8]) -> String {
    let mut key_block = [0u8; 64];
    if secret.len() > 64 {
        let hashed = sha256(secret);
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..secret.len()].copy_from_slice(secret);
    }
    let mut inner_buf = Vec::with_capacity(64 + message.len());
    for b in &key_block {
        inner_buf.push(b ^ 0x36);
    }
    inner_buf.extend_from_slice(message);
    let inner_hash = sha256(&inner_buf);

    let mut outer_buf = [0u8; 96];
    for (i, b) in key_block.iter().enumerate() {
        outer_buf[i] = b ^ 0x5c;
    }
    outer_buf[64..].copy_from_slice(&inner_hash);
    let digest = sha256(&outer_buf);

    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Parse comma-separated `Key=Value` OTLP header specifications (standard OTEL format).
pub fn parse_otlp_headers(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for entry in raw.split(',') {
        let trimmed = entry.trim();
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key: String = k
            .trim()
            .chars()
            .filter(|c| *c != '\r' && *c != '\n')
            .collect();
        let val: String = v
            .trim()
            .chars()
            .filter(|c| *c != '\r' && *c != '\n')
            .collect();
        if key.is_empty()
            || key.eq_ignore_ascii_case("content-type")
            || key.eq_ignore_ascii_case("content-length")
            || key.eq_ignore_ascii_case("host")
        {
            continue;
        }
        out.push((key, val));
    }
    out
}

impl ProxyConfig {
    pub fn effective_upstreams(&self) -> Vec<String> {
        if !self.upstream_base_urls.is_empty() {
            self.upstream_base_urls.clone()
        } else {
            vec![self.upstream_base_url.clone()]
        }
    }

    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = std::env::var("CTXIR_HOST") {
            if !v.is_empty() {
                cfg.host = v;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_PORT") {
            if let Ok(p) = v.parse::<u16>() {
                cfg.port = p;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_UPSTREAM") {
            if !v.is_empty() {
                cfg.upstream_base_url = v;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_UPSTREAMS") {
            let parsed: Vec<String> = v
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect();
            if !parsed.is_empty() {
                cfg.upstream_base_url = parsed[0].clone();
                cfg.upstream_base_urls = parsed;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_ANTHROPIC_TTL") {
            if !v.is_empty() {
                cfg.anthropic_cache_ttl = Some(v);
            }
        }
        if let Ok(v) = std::env::var("CTXIR_STRICT_LINT") {
            let low = v.trim().to_ascii_lowercase();
            cfg.strict_lint = matches!(low.as_str(), "1" | "true" | "yes");
        }
        if let Ok(v) = std::env::var("CTXIR_NO_EXTRACT_VOLATILE") {
            let low = v.trim().to_ascii_lowercase();
            if matches!(low.as_str(), "1" | "true" | "yes") {
                cfg.extract_volatile_ephemerals = false;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_HEALTH_INTERVAL_S") {
            if let Ok(secs) = v.parse::<f64>() {
                if secs > 0.0 {
                    cfg.health_check_interval_ms = (secs * 1000.0).round() as u64;
                }
            }
        }
        if let Ok(v) = std::env::var("CTXIR_HEALTH_PATH") {
            cfg.health_check_path = v;
        }
        if let Ok(v) = std::env::var("CTXIR_CA_CERT") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.ca_cert_path = Some(trimmed.to_owned());
            }
        }
        if let Ok(v) = std::env::var("CTXIR_OTLP_ENDPOINT") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.otlp_endpoint = Some(trimmed.to_owned());
            }
        }
        if let Ok(v) = std::env::var("CTXIR_OTLP_SERVICE_NAME") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.otlp_service_name = trimmed.to_owned();
            }
        }
        if let Ok(v) = std::env::var("CTXIR_OTLP_HEADERS") {
            let parsed = parse_otlp_headers(&v);
            if !parsed.is_empty() {
                cfg.otlp_headers = parsed;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_RATE_LIMIT_RPM") {
            if let Ok(rpm) = v.trim().parse::<u32>() {
                cfg.rate_limit_rpm = rpm;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_RATE_LIMIT_BURST") {
            if let Ok(burst) = v.trim().parse::<u32>() {
                cfg.rate_limit_burst = burst;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_PROXY_API_KEY") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.proxy_api_key = Some(trimmed.to_owned());
            }
        }
        if let Ok(v) = std::env::var("CTXIR_TENANT_DAILY_TOKENS") {
            if let Ok(cap) = v.trim().parse::<u64>() {
                cfg.tenant_daily_tokens = cap;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_TENANT_DAILY_BUDGET_USD") {
            if let Ok(cap) = v.trim().parse::<f64>() {
                if cap.is_finite() && cap >= 0.0 {
                    cfg.tenant_daily_budget_usd = cap;
                }
            }
        }
        if let Ok(v) = std::env::var("CTXIR_PRICING_PROFILE") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.pricing_profile = trimmed.to_owned();
            }
        }
        if let Ok(v) = std::env::var("CTXIR_CORS_ORIGIN") {
            let trimmed: String = v.trim().chars().filter(|c| *c != '\r' && *c != '\n').collect();
            if !trimmed.is_empty() {
                cfg.cors_allow_origin = Some(trimmed);
            }
        }
        if let Ok(v) = std::env::var("CTXIR_POLICY_FILE") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.policy_file = Some(trimmed.to_owned());
            }
        }
        if let Ok(v) = std::env::var("CTXIR_POLICY_WATCH_INTERVAL_S") {
            if let Ok(secs) = v.trim().parse::<f64>() {
                if secs > 0.0 {
                    cfg.policy_watch_interval_ms = (secs * 1000.0).round() as u64;
                }
            }
        }
        if let Ok(v) = std::env::var("CTXIR_STATE_FILE") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.state_file = Some(trimmed.to_owned());
            }
        }
        if let Ok(v) = std::env::var("CTXIR_AUDIT_LOG") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.audit_log_path = Some(trimmed.to_owned());
            }
        }
        if let Ok(v) = std::env::var("CTXIR_WEBHOOK_URL") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.webhook_url = Some(trimmed.to_owned());
            }
        }
        if let Ok(v) = std::env::var("CTXIR_WEBHOOK_SECRET") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.webhook_secret = Some(trimmed.to_owned());
            }
        }
        if let Ok(v) = std::env::var("CTXIR_DEBUG_REQUESTS") {
            if matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes") {
                cfg.debug_requests = true;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_NO_AUTO_DIFF_HEAL") {
            if matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes") {
                cfg.auto_diff_heal = false;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_COMPACT_TOOL_CHARS") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.compact_tool_chars = n;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_COMPACT_ABOVE_TOKENS") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.compact_above_tokens = n;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_PREFIX_AFFINITY_QUEUE") {
            if matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes") {
                cfg.prefix_affinity_queue = true;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_FALLBACK_UPSTREAM") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.fallback_upstream = Some(trimmed.to_owned());
            }
        }
        if let Ok(v) = std::env::var("CTXIR_SPILLOVER_ABOVE_TOKENS") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.spillover_above_tokens = n;
            }
        }
        if let Ok(v) = std::env::var("CTXIR_FALLBACK_MODEL") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.fallback_model = Some(trimmed.to_owned());
            }
        }
        if let Ok(v) = std::env::var("CTXIR_INJECT_STREAM_USAGE") {
            if matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes") {
                cfg.inject_stream_usage = true;
            }
        }
        cfg
    }
}

#[derive(Debug, Default)]
pub struct ProxyMetrics {
    pub requests_total: u64,
    pub healed_requests: u64,
    pub passthrough_requests: u64,
    pub error_requests: u64,
    pub volatile_lines_extracted: u64,
    pub failover_events: u64,
    pub rate_limited_requests: u64,
    pub unauthorized_requests: u64,
    pub quota_exceeded_requests: u64,
    pub budget_exceeded_requests: u64,
    pub policy_denied_requests: u64,
    pub policy_reloads: u64,
    pub policy_reload_errors: u64,
    pub otlp_spans_exported: u64,
    pub otlp_export_errors: u64,
    pub webhooks_delivered: u64,
    pub webhook_errors: u64,
    pub audit_events_written: u64,
    pub upstream_usage_responses: u64,
    pub upstream_prompt_tokens_total: u64,
    pub upstream_cached_tokens_total: u64,
    upstream_cache_reported_prompt_tokens: u64,
    pub real_upstream_cost_usd_today: f64,
    pub real_upstream_savings_usd_today: f64,
    pub diff_healed_lines_total: u64,
    pub compacted_tool_outputs_total: u64,
    pub compacted_chars_saved_total: u64,
    pub prefix_queue_reordered_total: u64,
    pub spillover_requests_total: u64,
    ttft_sum_ms: f64,
    ttft_count: u64,
    sim_hit_sum: f64,
    sim_hit_count: u64,
    unique_prefixes: HashSet<String>,
    protocol_counts: BTreeMap<String, u64>,
    replica_counts: BTreeMap<String, u64>,
    replica_health: BTreeMap<String, bool>,
    tenant_tokens_today: BTreeMap<String, u64>,
    tenant_cost_usd_today: BTreeMap<String, f64>,
    tenant_savings_usd_today: BTreeMap<String, f64>,
    recent_events: Vec<Value>,
    pub last_stable_prefix_hash: Option<String>,
}

impl ProxyMetrics {
    pub fn init_replicas(&mut self, urls: &[String]) {
        for url in urls {
            self.replica_health.entry(url.clone()).or_insert(true);
        }
    }

    pub fn set_replica_health(&mut self, url: &str, healthy: bool) {
        self.replica_health.insert(url.to_owned(), healthy);
    }

    pub fn is_replica_healthy(&self, url: &str) -> bool {
        self.replica_health.get(url).copied().unwrap_or(true)
    }

    pub fn replica_health_snapshot(&self) -> BTreeMap<String, bool> {
        self.replica_health.clone()
    }
    pub fn record_healed(
        &mut self,
        protocol: &str,
        path: &str,
        replica: &str,
        extracted_count: usize,
        sim_hit_ratio: f64,
        stable_prefix_hash: Option<String>,
    ) {
        self.requests_total += 1;
        if extracted_count > 0 {
            self.healed_requests += 1;
            self.volatile_lines_extracted += extracted_count as u64;
        }
        self.sim_hit_sum += sim_hit_ratio;
        self.sim_hit_count += 1;
        *self.protocol_counts.entry(protocol.to_owned()).or_insert(0) += 1;
        *self.replica_counts.entry(replica.to_owned()).or_insert(0) += 1;
        if let Some(ref h) = stable_prefix_hash {
            self.unique_prefixes.insert(h.clone());
            self.last_stable_prefix_hash = Some(h.clone());
        }
        let clean_path = path.split('?').next().unwrap_or(path);
        self.recent_events.push(json!({
            "protocol": protocol,
            "path": clean_path,
            "replica": replica,
            "auto_healed": extracted_count > 0,
            "extracted_count": extracted_count,
            "stable_prefix_hash": stable_prefix_hash,
            "simulated_cache_hit_ratio": (sim_hit_ratio * 10_000.0).round() / 10_000.0,
        }));
        if self.recent_events.len() > 25 {
            let drain_count = self.recent_events.len() - 25;
            self.recent_events.drain(..drain_count);
        }
    }

    pub fn record_failover(&mut self) {
        self.failover_events += 1;
    }

    pub fn record_rate_limited(&mut self) {
        self.requests_total += 1;
        self.rate_limited_requests += 1;
    }

    pub fn record_unauthorized(&mut self) {
        self.requests_total += 1;
        self.unauthorized_requests += 1;
    }

    pub fn record_quota_exceeded(&mut self) {
        self.requests_total += 1;
        self.quota_exceeded_requests += 1;
    }

    pub fn record_budget_exceeded(&mut self) {
        self.requests_total += 1;
        self.budget_exceeded_requests += 1;
    }

    pub fn record_policy_denied(&mut self) {
        self.requests_total += 1;
        self.policy_denied_requests += 1;
    }

    pub fn record_policy_reloaded(&mut self) -> u64 {
        self.policy_reloads += 1;
        self.policy_reloads
    }

    pub fn record_policy_reload_error(&mut self) {
        self.policy_reload_errors += 1;
    }

    pub fn record_webhook_delivered(&mut self) {
        self.webhooks_delivered += 1;
    }

    pub fn record_webhook_error(&mut self) {
        self.webhook_errors += 1;
    }

    pub fn record_audit_event(&mut self) {
        self.audit_events_written += 1;
    }

    pub fn record_diff_heal(&mut self, lines: usize) {
        self.diff_healed_lines_total += lines as u64;
    }

    pub fn record_compaction(&mut self, tools: usize, chars_saved: usize) {
        self.compacted_tool_outputs_total += tools as u64;
        self.compacted_chars_saved_total += chars_saved as u64;
    }

    pub fn record_queue_reordered(&mut self) {
        self.prefix_queue_reordered_total += 1;
    }

    pub fn record_spillover(&mut self) {
        self.spillover_requests_total += 1;
    }

    pub fn record_ttft(&mut self, ttft_ms: f64) {
        self.ttft_sum_ms += ttft_ms;
        self.ttft_count += 1;
    }

    pub fn avg_ttft_ms(&self) -> f64 {
        if self.ttft_count == 0 {
            0.0
        } else {
            ((self.ttft_sum_ms / self.ttft_count as f64) * 100.0).round() / 100.0
        }
    }

    pub fn record_upstream_usage(
        &mut self,
        prompt_tokens: u64,
        cached_tokens: u64,
        has_explicit_cache: bool,
        real_cost_usd: f64,
        real_savings_usd: f64,
    ) {
        self.upstream_usage_responses += 1;
        self.upstream_prompt_tokens_total += prompt_tokens;
        self.real_upstream_cost_usd_today =
            round_usd(self.real_upstream_cost_usd_today + real_cost_usd);
        self.real_upstream_savings_usd_today =
            round_usd(self.real_upstream_savings_usd_today + real_savings_usd);
        if has_explicit_cache {
            self.upstream_cache_reported_prompt_tokens += prompt_tokens;
            self.upstream_cached_tokens_total += cached_tokens;
        }
    }

    pub fn real_upstream_cache_hit_ratio(&self) -> Option<f64> {
        if self.upstream_cache_reported_prompt_tokens == 0 {
            None
        } else {
            let ratio = self.upstream_cached_tokens_total as f64
                / self.upstream_cache_reported_prompt_tokens as f64;
            Some((ratio * 1_000_000.0).round() / 1_000_000.0)
        }
    }

    pub fn set_tenant_tokens_today(&mut self, tenant: &str, used: u64) {
        if self.tenant_tokens_today.len() >= 4096 && !self.tenant_tokens_today.contains_key(tenant) {
            return;
        }
        self.tenant_tokens_today.insert(tenant.to_owned(), used);
    }

    pub fn set_tenant_cost_today(&mut self, tenant: &str, cost_usd: f64, savings_usd: f64) {
        if self.tenant_cost_usd_today.len() >= 4096
            && !self.tenant_cost_usd_today.contains_key(tenant)
        {
            return;
        }
        self.tenant_cost_usd_today
            .insert(tenant.to_owned(), round_usd(cost_usd));
        self.tenant_savings_usd_today
            .insert(tenant.to_owned(), round_usd(savings_usd));
    }

    pub fn reset_tenant_tokens_today(&mut self) {
        self.tenant_tokens_today.clear();
        self.tenant_cost_usd_today.clear();
        self.tenant_savings_usd_today.clear();
    }

    pub fn record_otlp_exported(&mut self) {
        self.otlp_spans_exported += 1;
    }

    pub fn record_otlp_error(&mut self) {
        self.otlp_export_errors += 1;
    }

    pub fn record_passthrough(&mut self) {
        self.requests_total += 1;
        self.passthrough_requests += 1;
    }

    pub fn record_error(&mut self) {
        self.requests_total += 1;
        self.error_requests += 1;
    }

    pub fn avg_sim_hit_ratio(&self) -> f64 {
        if self.sim_hit_count == 0 {
            0.0
        } else {
            ((self.sim_hit_sum / self.sim_hit_count as f64) * 1_000_000.0).round() / 1_000_000.0
        }
    }

    pub fn snapshot_json(&self) -> Value {
        let total_cost = round_usd(self.tenant_cost_usd_today.values().sum());
        let total_savings = round_usd(self.tenant_savings_usd_today.values().sum());
        json!({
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
            "avg_simulated_cache_hit_ratio": self.avg_sim_hit_ratio(),
            "upstream_usage_responses": self.upstream_usage_responses,
            "upstream_prompt_tokens_total": self.upstream_prompt_tokens_total,
            "upstream_cached_tokens_total": self.upstream_cached_tokens_total,
            "real_upstream_cache_hit_ratio": self.real_upstream_cache_hit_ratio(),
            "real_upstream_cost_usd_today": self.real_upstream_cost_usd_today,
            "real_upstream_savings_usd_today": self.real_upstream_savings_usd_today,
            "diff_healed_lines_total": self.diff_healed_lines_total,
            "compacted_tool_outputs_total": self.compacted_tool_outputs_total,
            "compacted_chars_saved_total": self.compacted_chars_saved_total,
            "prefix_queue_reordered_total": self.prefix_queue_reordered_total,
            "spillover_requests_total": self.spillover_requests_total,
            "avg_ttft_ms": self.avg_ttft_ms(),
            "unique_stable_prefixes": self.unique_prefixes.len(),
            "requests_by_protocol": self.protocol_counts,
            "requests_by_replica": self.replica_counts,
            "replica_health": self.replica_health,
            "tenant_tokens_today": self.tenant_tokens_today,
            "tenant_cost_usd_today": self.tenant_cost_usd_today,
            "tenant_savings_usd_today": self.tenant_savings_usd_today,
            "total_estimated_cost_usd_today": total_cost,
            "total_estimated_savings_usd_today": total_savings,
            "last_stable_prefix_hash": self.last_stable_prefix_hash,
            "recent_events": self.recent_events,
        })
    }

    pub fn to_prometheus(&self) -> String {
        let mut lines = vec![
            "# HELP ctxir_proxy_requests_total Total HTTP requests handled by ctxir proxy.".to_owned(),
            "# TYPE ctxir_proxy_requests_total counter".to_owned(),
            format!("ctxir_proxy_requests_total {}", self.requests_total),
            "# HELP ctxir_proxy_healed_requests_total Requests with volatile lines auto-healed out of system prompts.".to_owned(),
            "# TYPE ctxir_proxy_healed_requests_total counter".to_owned(),
            format!("ctxir_proxy_healed_requests_total {}", self.healed_requests),
            "# HELP ctxir_proxy_passthrough_requests_total Requests forwarded without context rewriting.".to_owned(),
            "# TYPE ctxir_proxy_passthrough_requests_total counter".to_owned(),
            format!("ctxir_proxy_passthrough_requests_total {}", self.passthrough_requests),
            "# HELP ctxir_proxy_error_requests_total Requests that failed validation or upstream forwarding.".to_owned(),
            "# TYPE ctxir_proxy_error_requests_total counter".to_owned(),
            format!("ctxir_proxy_error_requests_total {}", self.error_requests),
            "# HELP ctxir_proxy_volatile_lines_extracted_total Volatile timestamp/request-id lines moved to Ephemeral stratum.".to_owned(),
            "# TYPE ctxir_proxy_volatile_lines_extracted_total counter".to_owned(),
            format!("ctxir_proxy_volatile_lines_extracted_total {}", self.volatile_lines_extracted),
            "# HELP ctxir_proxy_failover_events_total Automatic replica failover hops triggered by unreachable primaries.".to_owned(),
            "# TYPE ctxir_proxy_failover_events_total counter".to_owned(),
            format!("ctxir_proxy_failover_events_total {}", self.failover_events),
            "# HELP ctxir_proxy_rate_limited_requests_total LLM requests rejected with HTTP 429 by per-tenant token-bucket rate limiting.".to_owned(),
            "# TYPE ctxir_proxy_rate_limited_requests_total counter".to_owned(),
            format!("ctxir_proxy_rate_limited_requests_total {}", self.rate_limited_requests),
            "# HELP ctxir_proxy_unauthorized_requests_total Requests rejected with HTTP 401 by inbound proxy authentication.".to_owned(),
            "# TYPE ctxir_proxy_unauthorized_requests_total counter".to_owned(),
            format!("ctxir_proxy_unauthorized_requests_total {}", self.unauthorized_requests),
            "# HELP ctxir_proxy_quota_exceeded_requests_total Requests rejected with HTTP 429 by per-tenant daily input token quota.".to_owned(),
            "# TYPE ctxir_proxy_quota_exceeded_requests_total counter".to_owned(),
            format!("ctxir_proxy_quota_exceeded_requests_total {}", self.quota_exceeded_requests),
            "# HELP ctxir_proxy_budget_exceeded_requests_total Requests rejected with HTTP 429 by per-tenant daily USD spend cap.".to_owned(),
            "# TYPE ctxir_proxy_budget_exceeded_requests_total counter".to_owned(),
            format!("ctxir_proxy_budget_exceeded_requests_total {}", self.budget_exceeded_requests),
            "# HELP ctxir_proxy_policy_denied_requests_total Requests rejected with HTTP 403 by per-tenant model allowlist policy.".to_owned(),
            "# TYPE ctxir_proxy_policy_denied_requests_total counter".to_owned(),
            format!("ctxir_proxy_policy_denied_requests_total {}", self.policy_denied_requests),
            "# HELP ctxir_proxy_policy_reloads_total Successful live policy file hot-reloads (via admin API or file watch).".to_owned(),
            "# TYPE ctxir_proxy_policy_reloads_total counter".to_owned(),
            format!("ctxir_proxy_policy_reloads_total {}", self.policy_reloads),
            "# HELP ctxir_proxy_policy_reload_errors_total Failed live policy reload attempts (previous policy preserved).".to_owned(),
            "# TYPE ctxir_proxy_policy_reload_errors_total counter".to_owned(),
            format!("ctxir_proxy_policy_reload_errors_total {}", self.policy_reload_errors),
            "# HELP ctxir_proxy_otlp_spans_exported_total OpenTelemetry OTLP/JSON spans successfully pushed to the configured collector.".to_owned(),
            "# TYPE ctxir_proxy_otlp_spans_exported_total counter".to_owned(),
            format!("ctxir_proxy_otlp_spans_exported_total {}", self.otlp_spans_exported),
            "# HELP ctxir_proxy_otlp_export_errors_total Failed OpenTelemetry OTLP/JSON span export attempts.".to_owned(),
            "# TYPE ctxir_proxy_otlp_export_errors_total counter".to_owned(),
            format!("ctxir_proxy_otlp_export_errors_total {}", self.otlp_export_errors),
            "# HELP ctxir_proxy_webhooks_delivered_total Governance webhook events successfully delivered to the configured endpoint.".to_owned(),
            "# TYPE ctxir_proxy_webhooks_delivered_total counter".to_owned(),
            format!("ctxir_proxy_webhooks_delivered_total {}", self.webhooks_delivered),
            "# HELP ctxir_proxy_webhook_errors_total Failed governance webhook delivery attempts.".to_owned(),
            "# TYPE ctxir_proxy_webhook_errors_total counter".to_owned(),
            format!("ctxir_proxy_webhook_errors_total {}", self.webhook_errors),
            "# HELP ctxir_proxy_audit_events_written_total Sanitized governance events appended to the configured JSONL audit log.".to_owned(),
            "# TYPE ctxir_proxy_audit_events_written_total counter".to_owned(),
            format!("ctxir_proxy_audit_events_written_total {}", self.audit_events_written),
            "# HELP ctxir_proxy_avg_simulated_cache_hit_ratio Rolling average simulated KV-cache prefix hit ratio (0.0-1.0).".to_owned(),
            "# TYPE ctxir_proxy_avg_simulated_cache_hit_ratio gauge".to_owned(),
            format!("ctxir_proxy_avg_simulated_cache_hit_ratio {}", self.avg_sim_hit_ratio()),
            "# HELP ctxir_proxy_upstream_usage_responses_total Upstream LLM responses reporting real token usage.".to_owned(),
            "# TYPE ctxir_proxy_upstream_usage_responses_total counter".to_owned(),
            format!("ctxir_proxy_upstream_usage_responses_total {}", self.upstream_usage_responses),
            "# HELP ctxir_proxy_upstream_prompt_tokens_total Real upstream-reported prompt/input tokens.".to_owned(),
            "# TYPE ctxir_proxy_upstream_prompt_tokens_total counter".to_owned(),
            format!("ctxir_proxy_upstream_prompt_tokens_total {}", self.upstream_prompt_tokens_total),
            "# HELP ctxir_proxy_upstream_cached_tokens_total Real upstream-reported KV-cached prompt tokens.".to_owned(),
            "# TYPE ctxir_proxy_upstream_cached_tokens_total counter".to_owned(),
            format!("ctxir_proxy_upstream_cached_tokens_total {}", self.upstream_cached_tokens_total),
            "# HELP ctxir_proxy_real_upstream_cache_hit_ratio Real upstream-reported KV-cache hit ratio (0.0-1.0, 0 when unreported).".to_owned(),
            "# TYPE ctxir_proxy_real_upstream_cache_hit_ratio gauge".to_owned(),
            format!("ctxir_proxy_real_upstream_cache_hit_ratio {}", self.real_upstream_cache_hit_ratio().unwrap_or(0.0)),
            "# HELP ctxir_proxy_real_upstream_cost_usd_today Reconciled USD input cost computed from real upstream-reported token usage.".to_owned(),
            "# TYPE ctxir_proxy_real_upstream_cost_usd_today gauge".to_owned(),
            format!("ctxir_proxy_real_upstream_cost_usd_today {:.6}", self.real_upstream_cost_usd_today),
            "# HELP ctxir_proxy_real_upstream_savings_usd_today Reconciled USD KV-cache savings computed from real upstream-reported cached tokens.".to_owned(),
            "# TYPE ctxir_proxy_real_upstream_savings_usd_today gauge".to_owned(),
            format!("ctxir_proxy_real_upstream_savings_usd_today {:.6}", self.real_upstream_savings_usd_today),
            "# HELP ctxir_proxy_diff_healed_lines_total Dynamic system-prompt lines auto-discovered via stateful prefix diffing.".to_owned(),
            "# TYPE ctxir_proxy_diff_healed_lines_total counter".to_owned(),
            format!("ctxir_proxy_diff_healed_lines_total {}", self.diff_healed_lines_total),
            "# HELP ctxir_proxy_compacted_tool_outputs_total Oversized stale tool outputs compacted at prefix-safe checkpoints.".to_owned(),
            "# TYPE ctxir_proxy_compacted_tool_outputs_total counter".to_owned(),
            format!("ctxir_proxy_compacted_tool_outputs_total {}", self.compacted_tool_outputs_total),
            "# HELP ctxir_proxy_compacted_chars_saved_total Characters eliminated by checkpoint-batched tool output compaction.".to_owned(),
            "# TYPE ctxir_proxy_compacted_chars_saved_total counter".to_owned(),
            format!("ctxir_proxy_compacted_chars_saved_total {}", self.compacted_chars_saved_total),
            "# HELP ctxir_proxy_prefix_queue_reordered_total Concurrent requests reordered to coalesce identical KV prefixes.".to_owned(),
            "# TYPE ctxir_proxy_prefix_queue_reordered_total counter".to_owned(),
            format!("ctxir_proxy_prefix_queue_reordered_total {}", self.prefix_queue_reordered_total),
            "# HELP ctxir_proxy_spillover_requests_total Requests spilled over to --fallback-upstream due to context overflow or primary upstream errors.".to_owned(),
            "# TYPE ctxir_proxy_spillover_requests_total counter".to_owned(),
            format!("ctxir_proxy_spillover_requests_total {}", self.spillover_requests_total),
            "# HELP ctxir_proxy_avg_ttft_ms Rolling average measured upstream Time-To-First-Token / first-byte latency in milliseconds.".to_owned(),
            "# TYPE ctxir_proxy_avg_ttft_ms gauge".to_owned(),
            format!("ctxir_proxy_avg_ttft_ms {:.2}", self.avg_ttft_ms()),
            "# HELP ctxir_proxy_unique_stable_prefixes Distinct stable prefix BLAKE3 hashes observed.".to_owned(),
            "# TYPE ctxir_proxy_unique_stable_prefixes gauge".to_owned(),
            format!("ctxir_proxy_unique_stable_prefixes {}", self.unique_prefixes.len()),
            "# HELP ctxir_proxy_requests_by_protocol_total Processed LLM requests labeled by wire protocol.".to_owned(),
            "# TYPE ctxir_proxy_requests_by_protocol_total counter".to_owned(),
        ];
        for (proto, count) in &self.protocol_counts {
            let safe = proto.replace('\\', "\\\\").replace('"', "\\\"");
            lines.push(format!(
                "ctxir_proxy_requests_by_protocol_total{{protocol=\"{safe}\"}} {count}"
            ));
        }
        lines.push("# HELP ctxir_proxy_requests_by_replica_total Processed LLM requests labeled by Rendezvous-selected upstream replica.".to_owned());
        lines.push("# TYPE ctxir_proxy_requests_by_replica_total counter".to_owned());
        for (replica, count) in &self.replica_counts {
            let safe = replica.replace('\\', "\\\\").replace('"', "\\\"");
            lines.push(format!(
                "ctxir_proxy_requests_by_replica_total{{replica=\"{safe}\"}} {count}"
            ));
        }
        lines.push("# HELP ctxir_proxy_replica_healthy Active health status of each configured upstream replica (1=healthy, 0=unhealthy).".to_owned());
        lines.push("# TYPE ctxir_proxy_replica_healthy gauge".to_owned());
        for (replica, healthy) in &self.replica_health {
            let safe = replica.replace('\\', "\\\\").replace('"', "\\\"");
            let val = if *healthy { 1 } else { 0 };
            lines.push(format!(
                "ctxir_proxy_replica_healthy{{replica=\"{safe}\"}} {val}"
            ));
        }
        lines.push("# HELP ctxir_proxy_tenant_tokens_today Metered input tokens consumed by each tenant in the current UTC day.".to_owned());
        lines.push("# TYPE ctxir_proxy_tenant_tokens_today gauge".to_owned());
        for (tenant, used) in &self.tenant_tokens_today {
            let safe = tenant.replace('\\', "\\\\").replace('"', "\\\"");
            lines.push(format!(
                "ctxir_proxy_tenant_tokens_today{{tenant=\"{safe}\"}} {used}"
            ));
        }
        let total_cost = round_usd(self.tenant_cost_usd_today.values().sum());
        let total_savings = round_usd(self.tenant_savings_usd_today.values().sum());
        lines.push("# HELP ctxir_proxy_total_cost_usd_today Total estimated LLM input cost (USD) across all tenants in the current UTC day.".to_owned());
        lines.push("# TYPE ctxir_proxy_total_cost_usd_today gauge".to_owned());
        lines.push(format!("ctxir_proxy_total_cost_usd_today {total_cost:.6}"));
        lines.push("# HELP ctxir_proxy_total_savings_usd_today Total estimated KV-cache prefix savings (USD) across all tenants in the current UTC day.".to_owned());
        lines.push("# TYPE ctxir_proxy_total_savings_usd_today gauge".to_owned());
        lines.push(format!(
            "ctxir_proxy_total_savings_usd_today {total_savings:.6}"
        ));
        lines.push("# HELP ctxir_proxy_tenant_cost_usd_today Estimated LLM input cost (USD) attributed to each tenant in the current UTC day.".to_owned());
        lines.push("# TYPE ctxir_proxy_tenant_cost_usd_today gauge".to_owned());
        for (tenant, cost) in &self.tenant_cost_usd_today {
            let safe = tenant.replace('\\', "\\\\").replace('"', "\\\"");
            lines.push(format!(
                "ctxir_proxy_tenant_cost_usd_today{{tenant=\"{safe}\"}} {cost:.6}"
            ));
        }
        lines.push("# HELP ctxir_proxy_tenant_savings_usd_today Estimated KV-cache prefix savings (USD) attributed to each tenant in the current UTC day.".to_owned());
        lines.push("# TYPE ctxir_proxy_tenant_savings_usd_today gauge".to_owned());
        for (tenant, saved) in &self.tenant_savings_usd_today {
            let safe = tenant.replace('\\', "\\\\").replace('"', "\\\"");
            lines.push(format!(
                "ctxir_proxy_tenant_savings_usd_today{{tenant=\"{safe}\"}} {saved:.6}"
            ));
        }
        lines.push(String::new());
        lines.join("\n")
    }
}

fn round_usd(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

#[derive(Debug, Clone)]
pub struct HealOutcome {
    pub protocol: &'static str,
    pub model: String,
    pub input_tokens: usize,
    pub cached_tokens: usize,
    pub prefill_tokens: usize,
    pub body: Value,
    pub extra_upstream_headers: Vec<(String, String)>,
    pub extracted_volatile_lines: Vec<String>,
    pub extracted_volatile_count: usize,
    pub diff_healed_count: usize,
    pub compacted_tools_count: usize,
    pub compacted_chars_saved: usize,
    pub affinity_key: Option<String>,
    pub stable_prefix_hash: Option<String>,
    pub simulated_cache_hit_ratio: f64,
    pub estimated_cost_usd: f64,
    pub estimated_savings_usd: f64,
}

pub fn detect_route_protocol(path: &str) -> Option<&'static str> {
    let clean = path.split('?').next().unwrap_or(path).trim_end_matches('/');
    if clean.ends_with("/chat/completions") {
        Some("openai")
    } else if clean.ends_with("/api/chat") {
        Some("ollama")
    } else if clean.ends_with("/responses") {
        Some("openai_responses")
    } else if clean.ends_with("/messages") {
        Some("anthropic")
    } else {
        None
    }
}

fn canonicalize_value_keys(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted: BTreeMap<&str, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.as_str(), canonicalize_value_keys(v));
            }
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k.to_owned(), v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_value_keys).collect()),
        other => other.clone(),
    }
}

fn canonicalize_raw_tools_preserving_fields(raw_tools: &[Value]) -> Vec<Value> {
    let mut by_name: BTreeMap<String, Value> = BTreeMap::new();
    let mut unnamed: Vec<Value> = Vec::new();
    for raw in raw_tools {
        let Some(obj) = raw.as_object() else {
            unnamed.push(raw.clone());
            continue;
        };
        if obj.get("type").and_then(|v| v.as_str()) == Some("function")
            && obj.get("function").is_some_and(|v| v.is_object())
        {
            let mut tool_clone = obj.clone();
            let mut fn_clone = obj["function"].as_object().expect("checked").clone();
            let name = fn_clone
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            if let Some(params) = fn_clone.get("parameters") {
                fn_clone.insert("parameters".to_owned(), canonicalize_value_keys(params));
            }
            tool_clone.insert("function".to_owned(), Value::Object(fn_clone));
            if name.is_empty() {
                unnamed.push(Value::Object(tool_clone));
            } else {
                by_name.insert(name, Value::Object(tool_clone));
            }
        } else {
            let mut tool_clone = obj.clone();
            let name = tool_clone
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            for key in ["input_schema", "inputSchema", "parameters"] {
                if let Some(s) = tool_clone.get(key) {
                    tool_clone.insert(key.to_owned(), canonicalize_value_keys(s));
                }
            }
            if name.is_empty() {
                unnamed.push(Value::Object(tool_clone));
            } else {
                by_name.insert(name, Value::Object(tool_clone));
            }
        }
    }
    let mut out: Vec<Value> = by_name.into_values().collect();
    out.extend(unnamed);
    out
}

struct PromptTemplate {
    stable_lines: Vec<String>,
    stable_set: HashSet<String>,
    dynamic_indices: HashSet<usize>,
}

struct PrefixDiffHealer {
    templates: Vec<PromptTemplate>,
    max_templates: usize,
}

impl Default for PrefixDiffHealer {
    fn default() -> Self {
        Self {
            templates: Vec::new(),
            max_templates: 64,
        }
    }
}

impl PrefixDiffHealer {
    fn heal_system_text(&mut self, text: &str) -> (String, Vec<String>) {
        let norm_lines: Vec<String> = text.lines().map(|l| l.trim_end().to_owned()).collect();
        if norm_lines.len() < 3 {
            return (text.to_owned(), Vec::new());
        }
        let non_empty: Vec<&str> = norm_lines
            .iter()
            .map(String::as_str)
            .filter(|l| !l.trim().is_empty())
            .collect();
        if non_empty.len() < 3 {
            return (text.to_owned(), Vec::new());
        }
        let incoming_set: HashSet<String> = non_empty.iter().map(|s| (*s).to_owned()).collect();

        let mut best_idx: Option<usize> = None;
        let mut best_score = 0.0f64;
        for (idx, tpl) in self.templates.iter().enumerate() {
            if tpl.stable_set.is_empty() {
                continue;
            }
            let inter = incoming_set.intersection(&tpl.stable_set).count();
            let union = incoming_set.union(&tpl.stable_set).count();
            if union == 0 {
                continue;
            }
            let jaccard = inter as f64 / union as f64;
            let pos_ratio = if tpl.stable_lines.len() == norm_lines.len() {
                let matches = tpl
                    .stable_lines
                    .iter()
                    .zip(norm_lines.iter())
                    .filter(|(a, b)| a == b && !a.trim().is_empty())
                    .count();
                matches as f64 / non_empty.len().max(1) as f64
            } else {
                0.0
            };
            let score = jaccard.max(pos_ratio);
            if score >= 0.70 && score > best_score {
                best_score = score;
                best_idx = Some(idx);
            }
        }

        let Some(matched_idx) = best_idx else {
            if self.templates.len() >= self.max_templates {
                self.templates.remove(0);
            }
            self.templates.push(PromptTemplate {
                stable_lines: norm_lines,
                stable_set: incoming_set,
                dynamic_indices: HashSet::new(),
            });
            return (text.to_owned(), Vec::new());
        };

        let mut tpl = self.templates.remove(matched_idx);
        let result = if tpl.stable_lines.len() == norm_lines.len() {
            for (i, (prev, cur)) in tpl.stable_lines.iter().zip(norm_lines.iter()).enumerate() {
                if prev != cur {
                    tpl.dynamic_indices.insert(i);
                }
            }
            if tpl.dynamic_indices.is_empty() {
                (text.to_owned(), Vec::new())
            } else {
                let mut stable_out = Vec::new();
                let mut dynamic_out = Vec::new();
                for (i, line) in norm_lines.iter().enumerate() {
                    if tpl.dynamic_indices.contains(&i) {
                        if !line.trim().is_empty() {
                            dynamic_out.push(line.trim().to_owned());
                        }
                    } else {
                        stable_out.push(line.as_str());
                    }
                }
                tpl.stable_set = stable_out
                    .iter()
                    .filter(|l| !l.trim().is_empty())
                    .map(|l| (*l).to_owned())
                    .collect();
                (stable_out.join("\n").trim().to_owned(), dynamic_out)
            }
        } else {
            let invariant: HashSet<String> = tpl
                .stable_set
                .intersection(&incoming_set)
                .cloned()
                .collect();
            if invariant.len() == incoming_set.len() && invariant.len() == tpl.stable_set.len() {
                (text.to_owned(), Vec::new())
            } else {
                tpl.stable_set = invariant.clone();
                let mut stable_out = Vec::new();
                let mut dynamic_out = Vec::new();
                for line in &norm_lines {
                    if line.trim().is_empty() || invariant.contains(line) {
                        stable_out.push(line.as_str());
                    } else {
                        dynamic_out.push(line.trim().to_owned());
                    }
                }
                (stable_out.join("\n").trim().to_owned(), dynamic_out)
            }
        };
        self.templates.push(tpl);
        result
    }
}

fn compact_text_block(orig: &str, max_tool_chars: usize) -> Option<(String, usize)> {
    let char_count = orig.chars().count();
    if char_count <= max_tool_chars {
        return None;
    }
    let head_len = ((max_tool_chars as f64) * 0.65).round().max(64.0) as usize;
    let tail_len = max_tool_chars.saturating_sub(head_len).max(32);
    let head: String = orig.chars().take(head_len).collect();
    let tail_vec: Vec<char> = orig.chars().rev().take(tail_len).collect();
    let tail: String = tail_vec.into_iter().rev().collect();
    let digest = &sha256_hex(orig.as_bytes())[..8];
    let compacted = format!(
        "{head}\n... [ctxir:compacted {char_count} chars -> {} chars; sha={digest}] ...\n{tail}",
        head_len + tail_len
    );
    if compacted.len() < orig.len() {
        Some((compacted.clone(), orig.len() - compacted.len()))
    } else {
        None
    }
}

fn compact_tool_outputs_checkpoint(
    messages: Vec<Value>,
    max_tool_chars: usize,
) -> (Vec<Value>, usize, usize) {
    const KEEP_RECENT: usize = 4;
    const EPOCH_STEP: usize = 4;
    if max_tool_chars == 0 || messages.len() <= KEEP_RECENT {
        return (messages, 0, 0);
    }
    let raw_eligible = messages.len() - KEEP_RECENT;
    let frontier = (raw_eligible / EPOCH_STEP) * EPOCH_STEP;
    if frontier == 0 {
        return (messages, 0, 0);
    }

    let mut out = Vec::with_capacity(messages.len());
    let mut compacted_count = 0usize;
    let mut chars_saved = 0usize;
    for (idx, msg) in messages.into_iter().enumerate() {
        let mut did_compact = false;
        if idx < frontier {
            if let Some(obj) = msg.as_object() {
                // 1. OpenAI / Ollama Chat `role: "tool"`
                let is_tool = obj
                    .get("role")
                    .and_then(|v| v.as_str())
                    .is_some_and(|r| r.eq_ignore_ascii_case("tool"));
                if is_tool {
                    if let Some(orig) = obj.get("content").and_then(|v| v.as_str()) {
                        if let Some((compacted, saved)) = compact_text_block(orig, max_tool_chars) {
                            let mut cloned = obj.clone();
                            chars_saved += saved;
                            compacted_count += 1;
                            cloned.insert("content".to_owned(), Value::String(compacted));
                            out.push(Value::Object(cloned));
                            did_compact = true;
                        }
                    }
                }
                // 2. OpenAI Responses `type: "function_call_output"`
                if !did_compact
                    && obj.get("type").and_then(|v| v.as_str()) == Some("function_call_output")
                {
                    if let Some(orig) = obj.get("output").and_then(|v| v.as_str()) {
                        if let Some((compacted, saved)) = compact_text_block(orig, max_tool_chars) {
                            let mut cloned = obj.clone();
                            chars_saved += saved;
                            compacted_count += 1;
                            cloned.insert("output".to_owned(), Value::String(compacted));
                            out.push(Value::Object(cloned));
                            did_compact = true;
                        }
                    }
                }
                // 3. Anthropic Messages `content: [{"type": "tool_result", ...}]`
                if !did_compact {
                    if let Some(blocks) = obj.get("content").and_then(|v| v.as_array()) {
                        let mut new_blocks = Vec::with_capacity(blocks.len());
                        let mut msg_modified = false;
                        for blk in blocks {
                            if let Some(bobj) = blk.as_object() {
                                if bobj.get("type").and_then(|v| v.as_str()) == Some("tool_result") {
                                    if let Some(orig) = bobj.get("content").and_then(|v| v.as_str()) {
                                        if let Some((compacted, saved)) =
                                            compact_text_block(orig, max_tool_chars)
                                        {
                                            let mut bclone = bobj.clone();
                                            bclone.insert(
                                                "content".to_owned(),
                                                Value::String(compacted),
                                            );
                                            new_blocks.push(Value::Object(bclone));
                                            chars_saved += saved;
                                            compacted_count += 1;
                                            msg_modified = true;
                                            continue;
                                        }
                                    } else if let Some(subs) =
                                        bobj.get("content").and_then(|v| v.as_array())
                                    {
                                        let mut new_subs = Vec::with_capacity(subs.len());
                                        let mut blk_modified = false;
                                        for sub in subs {
                                            if let Some(sobj) = sub.as_object() {
                                                if sobj.get("type").and_then(|v| v.as_str())
                                                    == Some("text")
                                                {
                                                    if let Some(orig) =
                                                        sobj.get("text").and_then(|v| v.as_str())
                                                    {
                                                        if let Some((compacted, saved)) =
                                                            compact_text_block(orig, max_tool_chars)
                                                        {
                                                            let mut sclone = sobj.clone();
                                                            sclone.insert(
                                                                "text".to_owned(),
                                                                Value::String(compacted),
                                                            );
                                                            new_subs.push(Value::Object(sclone));
                                                            chars_saved += saved;
                                                            compacted_count += 1;
                                                            blk_modified = true;
                                                            continue;
                                                        }
                                                    }
                                                }
                                            }
                                            new_subs.push(sub.clone());
                                        }
                                        if blk_modified {
                                            let mut bclone = bobj.clone();
                                            bclone.insert(
                                                "content".to_owned(),
                                                Value::Array(new_subs),
                                            );
                                            new_blocks.push(Value::Object(bclone));
                                            msg_modified = true;
                                            continue;
                                        }
                                    }
                                }
                            }
                            new_blocks.push(blk.clone());
                        }
                        if msg_modified {
                            let mut cloned = obj.clone();
                            cloned.insert("content".to_owned(), Value::Array(new_blocks));
                            out.push(Value::Object(cloned));
                            did_compact = true;
                        }
                    }
                }
            }
        }
        if !did_compact {
            out.push(msg);
        }
    }
    (out, compacted_count, chars_saved)
}

fn estimate_messages_tokens(messages: &[Value]) -> usize {
    let mut total_chars = 0usize;
    for msg in messages {
        if let Some(obj) = msg.as_object() {
            if let Some(c) = obj.get("content") {
                match c {
                    Value::String(s) => total_chars += s.chars().count(),
                    Value::Array(parts) => {
                        for p in parts {
                            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                total_chars += t.chars().count();
                            } else if let Some(inner) = p.get("content").and_then(|v| v.as_str()) {
                                total_chars += inner.chars().count();
                            } else {
                                total_chars += p.to_string().chars().count();
                            }
                        }
                    }
                    Value::Null => {}
                    other => total_chars += other.to_string().chars().count(),
                }
            }
            if let Some(out_s) = obj.get("output").and_then(|v| v.as_str()) {
                total_chars += out_s.chars().count();
            }
            if let Some(tc) = obj.get("tool_calls") {
                if !tc.is_null() {
                    total_chars += tc.to_string().chars().count();
                }
            }
        } else {
            total_chars += msg.to_string().chars().count();
        }
    }
    if total_chars == 0 {
        0
    } else {
        total_chars.div_ceil(4).max(1)
    }
}

struct PrefixQueueState {
    in_flight: bool,
    last_key: Option<String>,
    streak: usize,
    next_id: u64,
    waiters: VecDeque<(u64, String)>,
    granted: Option<(u64, bool)>,
}

struct PrefixAffinityScheduler {
    max_streak: usize,
    state: Mutex<PrefixQueueState>,
    cond: Condvar,
}

struct PrefixQueueGuard<'a> {
    scheduler: &'a PrefixAffinityScheduler,
}

impl Drop for PrefixQueueGuard<'_> {
    fn drop(&mut self) {
        self.scheduler.release();
    }
}

impl PrefixAffinityScheduler {
    fn new(max_streak: usize) -> Self {
        Self {
            max_streak: max_streak.max(1),
            state: Mutex::new(PrefixQueueState {
                in_flight: false,
                last_key: None,
                streak: 0,
                next_id: 1,
                waiters: VecDeque::new(),
                granted: None,
            }),
            cond: Condvar::new(),
        }
    }

    fn acquire(&self, affinity_key: &str) -> (PrefixQueueGuard<'_>, bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.in_flight && st.waiters.is_empty() {
            st.in_flight = true;
            if st.last_key.as_deref() == Some(affinity_key) {
                st.streak += 1;
            } else {
                st.last_key = Some(affinity_key.to_owned());
                st.streak = 1;
            }
            return (PrefixQueueGuard { scheduler: self }, false);
        }

        let ticket = st.next_id;
        st.next_id += 1;
        st.waiters.push_back((ticket, affinity_key.to_owned()));
        while st.granted.map(|(t, _)| t) != Some(ticket) {
            st = self.cond.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        let (_, reordered) = st.granted.take().unwrap_or((ticket, false));
        (PrefixQueueGuard { scheduler: self }, reordered)
    }

    fn release(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.waiters.is_empty() {
            st.in_flight = false;
            st.granted = None;
            return;
        }
        let mut chosen_idx = 0usize;
        let mut reordered = false;
        if let Some(ref last) = st.last_key {
            if st.streak < self.max_streak {
                if let Some(idx) = st.waiters.iter().position(|(_, k)| k == last) {
                    chosen_idx = idx;
                    reordered = idx > 0;
                }
            }
        }
        let (ticket, key) = st.waiters.remove(chosen_idx).expect("non-empty waiters");
        if st.last_key.as_deref() == Some(key.as_str()) {
            st.streak += 1;
        } else {
            st.last_key = Some(key);
            st.streak = 1;
        }
        st.granted = Some((ticket, reordered));
        self.cond.notify_all();
    }
}

fn heal_chat_messages_losslessly(
    raw_msgs: &[Value],
    extract_volatile: bool,
    mut diff_healer: Option<&mut PrefixDiffHealer>,
    compact_tool_chars: usize,
    compact_above_tokens: usize,
) -> (Vec<Value>, Vec<Value>, Vec<String>, usize, usize, usize) {
    let eff_compact_chars = if compact_above_tokens > 0 {
        if estimate_messages_tokens(raw_msgs) > compact_above_tokens {
            if compact_tool_chars > 0 {
                compact_tool_chars
            } else {
                600
            }
        } else {
            0
        }
    } else {
        compact_tool_chars
    };
    let mut healed: Vec<Value> = Vec::with_capacity(raw_msgs.len() + 1);
    let mut extracted: Vec<String> = Vec::new();
    let mut diff_extracted = 0usize;
    let mut seen_non_system = false;

    for msg in raw_msgs {
        let Some(obj) = msg.as_object() else {
            healed.push(msg.clone());
            continue;
        };
        let role = obj
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_ascii_lowercase();
        let is_leading_system = (role == "system" || role == "developer") && !seen_non_system;
        if is_leading_system {
            if extract_volatile {
                if let Some(content_str) = obj.get("content").and_then(|v| v.as_str()) {
                    let (mut clean, mut vol) = split_volatile_lines(content_str);
                    if let Some(ref mut dh) = diff_healer {
                        if !clean.is_empty() {
                            let (clean2, dyn_lines) = dh.heal_system_text(&clean);
                            if !dyn_lines.is_empty() {
                                diff_extracted += dyn_lines.len();
                                vol.extend(dyn_lines);
                                clean = clean2;
                            }
                        }
                    }
                    if !vol.is_empty() {
                        extracted.extend(vol);
                        if !clean.is_empty() || obj.len() > 2 {
                            let mut cloned = obj.clone();
                            cloned.insert("content".to_owned(), Value::String(clean));
                            healed.push(Value::Object(cloned));
                        }
                        continue;
                    }
                }
            }
            healed.push(msg.clone());
        } else {
            seen_non_system = true;
            // Preserve non-system turns 100% verbatim (tool_calls, reasoning_content, thinking, images, content arrays).
            healed.push(msg.clone());
        }
    }

    let (healed_no_ephemeral, comp_tools, comp_chars) =
        compact_tool_outputs_checkpoint(healed, eff_compact_chars);

    let mut healed_wire = healed_no_ephemeral.clone();
    if !extracted.is_empty() {
        healed_wire.push(json!({
            "role": "user",
            "content": format!("[ephemeral id=auto-extracted-ephemeral]\n{}", extracted.join("\n")),
        }));
    }
    (
        healed_wire,
        healed_no_ephemeral,
        extracted,
        diff_extracted,
        comp_tools,
        comp_chars,
    )
}

fn extract_content_text(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut parts = Vec::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    parts.push(s.to_owned());
                } else if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                    parts.push(t.to_owned());
                }
            }
            parts.join("\n")
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn split_volatile_lines(text: &str) -> (String, Vec<String>) {
    let mut stable = Vec::new();
    let mut volatile = Vec::new();
    for line in text.lines() {
        if line_is_volatile(line) {
            volatile.push(line.trim().to_owned());
        } else {
            stable.push(line);
        }
    }
    (stable.join("\n").trim().to_owned(), volatile)
}

fn normalize_tools(raw_tools: &[Value]) -> Vec<ToolDef> {
    let mut by_name: BTreeMap<String, ToolDef> = BTreeMap::new();
    for raw in raw_tools {
        let tool = if raw.get("type").and_then(|v| v.as_str()) == Some("function")
            && raw.get("function").is_some_and(|v| v.is_object())
        {
            let f = &raw["function"];
            let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let desc = f.get("description").and_then(|v| v.as_str()).unwrap_or("");
            let schema = f
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            ToolDef::new(name, desc, schema).ok()
        } else {
            let name = raw.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let desc = raw.get("description").and_then(|v| v.as_str()).unwrap_or("");
            let schema = raw
                .get("input_schema")
                .or_else(|| raw.get("inputSchema"))
                .or_else(|| raw.get("parameters"))
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            ToolDef::new(name, desc, schema).ok()
        };
        if let Some(t) = tool {
            by_name.insert(t.name.clone(), t);
        }
    }
    by_name.into_values().collect()
}

fn build_frame_from_messages(
    msgs: &[Value],
    tools: Option<&[Value]>,
    extract_volatile: bool,
) -> Result<(ContextFrame, Vec<String>), String> {
    let mut frame = ContextFrame::new();
    let mut extracted = Vec::new();

    if let Some(raw_tools) = tools {
        let defs = normalize_tools(raw_tools);
        if !defs.is_empty() {
            frame = frame
                .with_tool_set("adapted-tools", defs)
                .map_err(|e| e.to_string())?;
        }
    }

    let mut seen_non_system = false;
    let mut sys_idx = 0usize;
    let mut turn_idx = 0usize;

    for msg in msgs {
        let raw_role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_ascii_lowercase();
        let role = match raw_role.as_str() {
            "model" => "assistant",
            "developer" => "system",
            other => other,
        };
        let text = extract_content_text(msg.get("content").unwrap_or(&Value::Null));

        if role == "system" && !seen_non_system {
            let clean = if extract_volatile {
                let (c, vol) = split_volatile_lines(&text);
                extracted.extend(vol);
                c
            } else {
                text
            };
            if !clean.is_empty() {
                frame = frame
                    .with_pinned_prefix(format!("sys-{sys_idx}"), clean)
                    .map_err(|e| e.to_string())?;
                sys_idx += 1;
            }
        } else {
            seen_non_system = true;
            let parsed_role = match role {
                "system" => Role::System,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                _ => Role::User,
            };
            let tool_call_id = msg
                .get("tool_call_id")
                .or_else(|| msg.get("tool_use_id"))
                .and_then(|v| v.as_str())
                .map(str::to_owned);
            let name = msg.get("name").and_then(|v| v.as_str()).map(str::to_owned);
            let mut turn_text = text;
            if let Some(tc) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                if !tc.is_empty() {
                    let tc_json = serde_json::to_string(&canonicalize_value_keys(&Value::Array(
                        tc.clone(),
                    )))
                    .unwrap_or_default();
                    if turn_text.is_empty() {
                        turn_text = tc_json;
                    } else {
                        turn_text = format!("{turn_text}\n{tc_json}");
                    }
                }
            }
            frame = frame
                .with_turn(
                    format!("turn-{turn_idx}"),
                    parsed_role,
                    turn_text,
                    tool_call_id,
                    name,
                )
                .map_err(|e| e.to_string())?;
            turn_idx += 1;
        }
    }

    if !extracted.is_empty() {
        frame = frame
            .upsert_ephemeral("auto-extracted-ephemeral", extracted.join("\n"))
            .map_err(|e| e.to_string())?;
    }

    Ok((frame, extracted))
}

/// Auto-heal a JSON request body for `/v1/chat/completions`, `/api/chat`, `/v1/responses`, or `/v1/messages`.
pub fn heal_proxy_payload(
    path: &str,
    body: &Value,
    simulator: &mut PrefixCacheSimulator,
    config: &ProxyConfig,
) -> Result<Option<HealOutcome>, String> {
    heal_proxy_payload_with_state(path, body, simulator, config, None)
}

fn heal_proxy_payload_with_state(
    path: &str,
    body: &Value,
    simulator: &mut PrefixCacheSimulator,
    config: &ProxyConfig,
    diff_healer: Option<&mut PrefixDiffHealer>,
) -> Result<Option<HealOutcome>, String> {
    let Some(protocol) = detect_route_protocol(path) else {
        return Ok(None);
    };
    let Some(obj) = body.as_object() else {
        return Ok(None);
    };

    let model = obj
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("default")
        .to_owned();
    let tools = obj.get("tools").and_then(|v| v.as_array()).map(Vec::as_slice);
    let temperature = obj.get("temperature").and_then(|v| v.as_f64());

    let mut norm_msgs: Vec<Value> = Vec::new();
    let mut precomputed_wire_msgs: Option<Vec<Value>> = None;
    let precomputed_extracted: Option<Vec<String>>;
    let mut diff_healed_count = 0usize;
    let mut compacted_tools_count = 0usize;
    let mut compacted_chars_saved = 0usize;

    let (provider, max_tokens) = match protocol {
        "openai" => {
            let Some(arr) = obj.get("messages").and_then(|v| v.as_array()) else {
                return Ok(None);
            };
            let active_diff = if config.extract_volatile_ephemerals && config.auto_diff_heal {
                diff_healer
            } else {
                None
            };
            let (wire_msgs, no_eph, ext, diff_cnt, comp_t, comp_c) = heal_chat_messages_losslessly(
                arr,
                config.extract_volatile_ephemerals,
                active_diff,
                config.compact_tool_chars,
                config.compact_above_tokens,
            );
            norm_msgs = no_eph;
            precomputed_wire_msgs = Some(wire_msgs);
            precomputed_extracted = Some(ext);
            diff_healed_count = diff_cnt;
            compacted_tools_count = comp_t;
            compacted_chars_saved = comp_c;
            let mt = obj.get("max_tokens").and_then(|v| v.as_u64()).map(|n| n as usize);
            (Provider::OpenAi, mt)
        }
        "ollama" => {
            let Some(arr) = obj.get("messages").and_then(|v| v.as_array()) else {
                return Ok(None);
            };
            let active_diff = if config.extract_volatile_ephemerals && config.auto_diff_heal {
                diff_healer
            } else {
                None
            };
            let (wire_msgs, no_eph, ext, diff_cnt, comp_t, comp_c) = heal_chat_messages_losslessly(
                arr,
                config.extract_volatile_ephemerals,
                active_diff,
                config.compact_tool_chars,
                config.compact_above_tokens,
            );
            norm_msgs = no_eph;
            precomputed_wire_msgs = Some(wire_msgs);
            precomputed_extracted = Some(ext);
            diff_healed_count = diff_cnt;
            compacted_tools_count = comp_t;
            compacted_chars_saved = comp_c;
            (Provider::Vllm, None)
        }
        "openai_responses" => {
            if !obj.contains_key("input") && !obj.contains_key("instructions") {
                return Ok(None);
            }
            let mut active_diff = if config.extract_volatile_ephemerals && config.auto_diff_heal {
                diff_healer
            } else {
                None
            };
            let mut ext_lines: Vec<String> = Vec::new();
            let mut clean_inst_opt: Option<String> = None;
            if let Some(inst) = obj.get("instructions").and_then(|v| v.as_str()) {
                if !inst.is_empty() {
                    let clean_inst = if config.extract_volatile_ephemerals {
                        let (mut c, mut vol) = split_volatile_lines(inst);
                        if let Some(ref mut dh) = active_diff {
                            if !c.is_empty() {
                                let (c2, dyn_lines) = dh.heal_system_text(&c);
                                if !dyn_lines.is_empty() {
                                    diff_healed_count += dyn_lines.len();
                                    vol.extend(dyn_lines);
                                    c = c2;
                                }
                            }
                        }
                        ext_lines.extend(vol);
                        c
                    } else {
                        inst.to_owned()
                    };
                    if !clean_inst.is_empty() {
                        norm_msgs.push(json!({"role": "system", "content": clean_inst}));
                    }
                    clean_inst_opt = Some(clean_inst);
                }
            }
            if let Some(inp) = obj.get("input") {
                match inp {
                    Value::String(s) => norm_msgs.push(json!({"role": "user", "content": s})),
                    Value::Array(items) => {
                        let mut est_buf: Vec<Value> = Vec::with_capacity(items.len() + 1);
                        if let Some(inst) = obj.get("instructions").and_then(|v| v.as_str()) {
                            est_buf.push(json!({"role": "system", "content": inst}));
                        }
                        est_buf.extend(items.iter().cloned());
                        let eff_compact = if config.compact_above_tokens > 0 {
                            if estimate_messages_tokens(&est_buf) > config.compact_above_tokens {
                                if config.compact_tool_chars > 0 {
                                    config.compact_tool_chars
                                } else {
                                    600
                                }
                            } else {
                                0
                            }
                        } else {
                            config.compact_tool_chars
                        };
                        let (comp_items, ct, cs) =
                            compact_tool_outputs_checkpoint(items.clone(), eff_compact);
                        compacted_tools_count = ct;
                        compacted_chars_saved = cs;
                        let has_structured = comp_items.iter().any(|item| {
                            matches!(
                                item.get("type").and_then(|v| v.as_str()),
                                Some("function_call" | "function_call_output")
                            )
                        });
                        if has_structured {
                            let mut wire_in = comp_items.clone();
                            if !ext_lines.is_empty() {
                                wire_in.push(json!({
                                    "role": "user",
                                    "content": format!("[ephemeral id=auto-extracted-ephemeral]\n{}", ext_lines.join("\n")),
                                }));
                            }
                            precomputed_wire_msgs = Some(wire_in);
                        }
                        for item in &comp_items {
                            if let Some(s) = item.as_str() {
                                norm_msgs.push(json!({"role": "user", "content": s}));
                            } else if item.get("type").and_then(|v| v.as_str())
                                == Some("function_call_output")
                            {
                                norm_msgs.push(json!({
                                    "role": "tool",
                                    "tool_call_id": item.get("call_id").cloned().unwrap_or(Value::Null),
                                    "content": item.get("output").and_then(|v| v.as_str()).unwrap_or(""),
                                }));
                            } else {
                                norm_msgs.push(item.clone());
                            }
                        }
                    }
                    other => norm_msgs.push(json!({"role": "user", "content": other.to_string()})),
                }
            }
            let _ = clean_inst_opt;
            precomputed_extracted = Some(ext_lines);
            let mt = obj
                .get("max_output_tokens")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize);
            (Provider::OpenAiResponses, mt)
        }
        "anthropic" => {
            let Some(arr) = obj.get("messages").and_then(|v| v.as_array()) else {
                return Ok(None);
            };
            let mut active_diff = if config.extract_volatile_ephemerals && config.auto_diff_heal {
                diff_healer
            } else {
                None
            };
            let mut ext_lines: Vec<String> = Vec::new();
            let mut est_buf: Vec<Value> = Vec::with_capacity(arr.len() + 1);
            if let Some(sys) = obj.get("system") {
                let sys_text = extract_content_text(sys);
                if !sys_text.is_empty() {
                    est_buf.push(json!({"role": "system", "content": sys_text}));
                    let clean_sys = if config.extract_volatile_ephemerals {
                        let (mut c, mut vol) = split_volatile_lines(&sys_text);
                        if let Some(ref mut dh) = active_diff {
                            if !c.is_empty() {
                                let (c2, dyn_lines) = dh.heal_system_text(&c);
                                if !dyn_lines.is_empty() {
                                    diff_healed_count += dyn_lines.len();
                                    vol.extend(dyn_lines);
                                    c = c2;
                                }
                            }
                        }
                        ext_lines.extend(vol);
                        c
                    } else {
                        sys_text
                    };
                    if !clean_sys.is_empty() {
                        norm_msgs.push(json!({"role": "system", "content": clean_sys}));
                    }
                }
            }
            est_buf.extend(arr.iter().cloned());
            let eff_compact = if config.compact_above_tokens > 0 {
                if estimate_messages_tokens(&est_buf) > config.compact_above_tokens {
                    if config.compact_tool_chars > 0 {
                        config.compact_tool_chars
                    } else {
                        600
                    }
                } else {
                    0
                }
            } else {
                config.compact_tool_chars
            };
            let (comp_arr, ct, cs) = compact_tool_outputs_checkpoint(arr.clone(), eff_compact);
            compacted_tools_count = ct;
            compacted_chars_saved = cs;
            norm_msgs.extend(comp_arr.iter().cloned());
            precomputed_wire_msgs = Some(comp_arr);
            precomputed_extracted = Some(ext_lines);
            let mt = obj.get("max_tokens").and_then(|v| v.as_u64()).map(|n| n as usize);
            (Provider::Anthropic, mt)
        }
        _ => return Ok(None),
    };

    let (mut frame, mut extracted) = build_frame_from_messages(
        &norm_msgs,
        tools,
        if precomputed_extracted.is_some() {
            false
        } else {
            config.extract_volatile_ephemerals
        },
    )?;
    if let Some(pre_ext) = precomputed_extracted {
        if !pre_ext.is_empty() {
            frame = frame
                .upsert_ephemeral("auto-extracted-ephemeral", pre_ext.join("\n"))
                .map_err(|e| e.to_string())?;
        }
        extracted = pre_ext;
    }

    if config.strict_lint {
        let lint = frame.lint();
        if lint.has_errors() {
            let codes: Vec<&str> = lint.findings.iter().map(|f| f.code.as_str()).collect();
            return Err(format!("strict_lint blocked proxy dispatch: {codes:?}"));
        }
    }

    let sim_res = simulator.eval_request(&frame);
    let mut opts = CompileOptions::new(model.clone());
    if let Some(mt) = max_tokens {
        opts = opts.with_max_tokens(mt);
    }
    if let Some(temp) = temperature {
        opts = opts.with_temperature(temp);
    }
    if protocol == "anthropic" {
        if let Some(ref ttl) = config.anthropic_cache_ttl {
            opts = opts.with_anthropic_cache_ttl(ttl.clone());
        }
    }

    let compiled = frame.compile(provider, &opts);
    let mut out: Map<String, Value> = obj.clone();

    match protocol {
        "openai" | "ollama" => {
            if let Some(wire_msgs) = precomputed_wire_msgs {
                out.insert("messages".to_owned(), Value::Array(wire_msgs));
            }
            if let Some(raw_t) = tools {
                if !raw_t.is_empty() {
                    out.insert(
                        "tools".to_owned(),
                        Value::Array(canonicalize_raw_tools_preserving_fields(raw_t)),
                    );
                }
            }
            if protocol == "openai"
                && config.inject_stream_usage
                && out.get("stream") == Some(&Value::Bool(true))
                && !out.contains_key("stream_options")
            {
                out.insert(
                    "stream_options".to_owned(),
                    json!({"include_usage": true}),
                );
            }
            if protocol == "openai"
                && config.forward_prompt_cache_key
                && !out.contains_key("prompt_cache_key")
            {
                if let Some(k) = compiled.payload.get("prompt_cache_key") {
                    out.insert("prompt_cache_key".to_owned(), k.clone());
                }
            }
        }
        "openai_responses" => {
            if let Some(wire_in) = precomputed_wire_msgs {
                out.insert("input".to_owned(), Value::Array(wire_in));
            } else if let Some(i) = compiled.payload.get("input") {
                out.insert("input".to_owned(), i.clone());
            }
            if let Some(inst) = compiled.payload.get("instructions") {
                out.insert("instructions".to_owned(), inst.clone());
            }
            if let Some(t) = compiled.payload.get("tools") {
                out.insert("tools".to_owned(), t.clone());
            }
            if config.forward_prompt_cache_key && !out.contains_key("prompt_cache_key") {
                if let Some(k) = compiled.payload.get("prompt_cache_key") {
                    out.insert("prompt_cache_key".to_owned(), k.clone());
                }
            }
        }
        "anthropic" => {
            let base_arr = precomputed_wire_msgs
                .or_else(|| obj.get("messages").and_then(|v| v.as_array()).cloned())
                .unwrap_or_default();
            let has_structured_blocks = base_arr
                .iter()
                .any(|m| m.get("content").is_some_and(|c| c.is_array()));
            if !has_structured_blocks {
                if let Some(m) = compiled.payload.get("messages") {
                    out.insert("messages".to_owned(), m.clone());
                }
            } else {
                let mut preserved = base_arr;
                if !extracted.is_empty() {
                    preserved.push(json!({
                        "role": "user",
                        "content": format!("[ephemeral id=auto-extracted-ephemeral]\n{}", extracted.join("\n")),
                    }));
                }
                out.insert("messages".to_owned(), Value::Array(preserved));
            }
            if let Some(s) = compiled.payload.get("system") {
                out.insert("system".to_owned(), s.clone());
            }
            if let Some(raw_t) = tools {
                if !raw_t.is_empty() {
                    out.insert(
                        "tools".to_owned(),
                        Value::Array(canonicalize_raw_tools_preserving_fields(raw_t)),
                    );
                }
            }
        }
        _ => {}
    }

    let extra_upstream_headers = compiled.headers.into_iter().collect();
    let extracted_count = extracted.len();
    let affinity_key = frame
        .fork_through(Stratum::MemorySlice)
        .root_prefix_hash()
        .or_else(|| frame.stable_prefix_hash());
    Ok(Some(HealOutcome {
        protocol,
        model,
        input_tokens: frame.estimated_tokens(),
        cached_tokens: sim_res.cached_tokens,
        prefill_tokens: sim_res.prefill_tokens,
        body: Value::Object(out),
        extra_upstream_headers,
        extracted_volatile_lines: extracted,
        extracted_volatile_count: extracted_count,
        diff_healed_count,
        compacted_tools_count,
        compacted_chars_saved,
        affinity_key,
        stable_prefix_hash: frame.stable_prefix_hash(),
        simulated_cache_hit_ratio: sim_res.cache_hit_ratio,
        estimated_cost_usd: sim_res.actual_cost_usd,
        estimated_savings_usd: sim_res.saved_usd,
    }))
}

fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
            | "host"
            | "content-length"
            | "accept-encoding"
            | "expect"
            | "x-ctxir-api-key"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpstreamScheme {
    Http,
    #[cfg(feature = "tls")]
    Https,
}

#[derive(Debug, Clone)]
struct ParsedUpstream {
    raw_url: String,
    scheme: UpstreamScheme,
    host_header: String,
    #[cfg_attr(not(feature = "tls"), allow(dead_code))]
    server_name: String,
    connect_addr: String,
    base_path: String,
}

fn parse_upstream_url(base_url: &str) -> Result<ParsedUpstream, String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let (scheme, default_port, rest) = if let Some(r) = trimmed.strip_prefix("http://") {
        (UpstreamScheme::Http, 80u16, r)
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        #[cfg(not(feature = "tls"))]
        {
            let _ = r;
            return Err(
                "ctxir-proxy was compiled without the `tls` feature; rebuild with `--features tls` (default) or use `ctxir proxy` for HTTPS upstreams"
                    .to_owned(),
            );
        }
        #[cfg(feature = "tls")]
        {
            (UpstreamScheme::Https, 443u16, r)
        }
    } else {
        (UpstreamScheme::Http, 80u16, trimmed)
    };

    let (authority, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
        None => (rest, String::new()),
    };
    if authority.is_empty() {
        return Err(format!("invalid upstream URL `{base_url}`: missing host"));
    }

    let (server_name, connect_addr) = if authority.starts_with('[') {
        let Some(end) = authority.find(']') else {
            return Err(format!(
                "invalid IPv6 upstream URL `{base_url}`: missing closing `]`"
            ));
        };
        let host = authority[1..end].to_owned();
        let after = &authority[end + 1..];
        let addr = if after.starts_with(':') {
            authority.to_owned()
        } else {
            format!("{authority}:{default_port}")
        };
        (host, addr)
    } else if let Some((host, _port)) = authority.rsplit_once(':') {
        (host.to_owned(), authority.to_owned())
    } else {
        (authority.to_owned(), format!("{authority}:{default_port}"))
    };

    if server_name.is_empty() {
        return Err(format!("invalid upstream URL `{base_url}`: empty host"));
    }

    Ok(ParsedUpstream {
        raw_url: trimmed.to_owned(),
        scheme,
        host_header: authority.to_owned(),
        server_name,
        connect_addr,
        base_path,
    })
}

enum UpstreamStream {
    Plain(TcpStream),
    #[cfg(feature = "tls")]
    Tls(Box<StreamOwned<ClientConnection, TcpStream>>),
}

impl Read for UpstreamStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            UpstreamStream::Plain(s) => s.read(buf),
            #[cfg(feature = "tls")]
            UpstreamStream::Tls(s) => s.read(buf),
        }
    }
}

impl Write for UpstreamStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            UpstreamStream::Plain(s) => s.write(buf),
            #[cfg(feature = "tls")]
            UpstreamStream::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            UpstreamStream::Plain(s) => s.flush(),
            #[cfg(feature = "tls")]
            UpstreamStream::Tls(s) => s.flush(),
        }
    }
}

#[cfg(feature = "tls")]
#[allow(deprecated)]
fn tls_crypto_provider() -> Arc<rustls::crypto::CryptoProvider> {
    // Use `ring` so standalone release builds compile cleanly across Linux, Windows MSVC,
    // and macOS without requiring external CMake/NASM/OpenSSL toolchains.
    Arc::new(rustls::crypto::ring::default_provider())
}

#[cfg(feature = "tls")]
fn decode_base64_pem_body(input: &str) -> Result<Vec<u8>, String> {
    let mut vals = Vec::with_capacity(input.len());
    for b in input.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => 64,
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => return Err(format!("invalid base64 byte 0x{b:02x} in PEM certificate")),
        };
        vals.push(v);
    }
    if vals.len() % 4 != 0 {
        return Err("invalid base64 length in PEM certificate".to_owned());
    }
    let mut out = Vec::with_capacity((vals.len() / 4) * 3);
    let (chunks, _) = vals.as_chunks::<4>();
    for chunk in chunks {
        if chunk[0] == 64 || chunk[1] == 64 {
            return Err("invalid base64 padding in PEM certificate".to_owned());
        }
        out.push((chunk[0] << 2) | (chunk[1] >> 4));
        if chunk[2] != 64 {
            out.push((chunk[1] << 4) | (chunk[2] >> 2));
            if chunk[3] != 64 {
                out.push((chunk[2] << 6) | chunk[3]);
            }
        }
    }
    Ok(out)
}

/// Parse one or more `-----BEGIN CERTIFICATE-----` blocks from a PEM CA bundle without external crates.
#[cfg(feature = "tls")]
pub fn parse_pem_certificates(
    pem_text: &str,
) -> Result<Vec<rustls::pki_types::CertificateDer<'static>>, String> {
    const BEGIN: &str = "-----BEGIN CERTIFICATE-----";
    const END: &str = "-----END CERTIFICATE-----";
    let mut certs = Vec::new();
    let mut rest = pem_text;
    while let Some(start) = rest.find(BEGIN) {
        let after_begin = &rest[start + BEGIN.len()..];
        let Some(end) = after_begin.find(END) else {
            return Err("unterminated PEM CERTIFICATE block".to_owned());
        };
        let der = decode_base64_pem_body(&after_begin[..end])?;
        if der.is_empty() {
            return Err("empty PEM CERTIFICATE block".to_owned());
        }
        certs.push(rustls::pki_types::CertificateDer::from(der));
        rest = &after_begin[end + END.len()..];
    }
    if certs.is_empty() {
        return Err("no `-----BEGIN CERTIFICATE-----` blocks found in CA bundle".to_owned());
    }
    Ok(certs)
}

#[cfg(feature = "tls")]
fn build_tls_config(ca_cert_path: Option<&str>) -> Result<Arc<ClientConfig>, String> {
    let mut root_store = RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    if let Some(path) = ca_cert_path {
        let pem = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read custom CA bundle `{path}`: {e}"))?;
        let certs = parse_pem_certificates(&pem)
            .map_err(|e| format!("invalid custom CA bundle `{path}`: {e}"))?;
        let (added, _ignored) = root_store.add_parsable_certificates(certs);
        if added == 0 {
            return Err(format!(
                "custom CA bundle `{path}` contained no valid X.509 certificates"
            ));
        }
    }
    let mut cfg = ClientConfig::builder_with_provider(tls_crypto_provider())
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("failed to initialize rustls protocol versions: {e}"))?
        .with_root_certificates(root_store)
        .with_no_client_auth();
    cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Arc::new(cfg))
}

fn connect_upstream(
    replica: &ParsedUpstream,
    connect_timeout: Option<Duration>,
    io_timeout: Duration,
    #[cfg(feature = "tls")] tls_config: &Arc<ClientConfig>,
) -> Result<UpstreamStream, String> {
    let tcp = if let Some(ct) = connect_timeout {
        let addrs: Vec<SocketAddr> = replica
            .connect_addr
            .to_socket_addrs()
            .map_err(|e| format!("DNS resolution failed for {}: {e}", replica.connect_addr))?
            .collect();
        if addrs.is_empty() {
            return Err(format!("no socket addresses for {}", replica.connect_addr));
        }
        let mut last_err = None;
        let mut opened = None;
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, ct) {
                Ok(s) => {
                    opened = Some(s);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        match opened {
            Some(s) => s,
            None => {
                return Err(format!(
                    "TCP connect failed for {}: {}",
                    replica.connect_addr,
                    last_err
                        .map(|e| e.to_string())
                        .unwrap_or_else(|| "unknown error".to_owned())
                ))
            }
        }
    } else {
        TcpStream::connect(&replica.connect_addr)
            .map_err(|e| format!("TCP connect failed for {}: {e}", replica.connect_addr))?
    };

    let _ = tcp.set_read_timeout(Some(io_timeout));
    let _ = tcp.set_write_timeout(Some(io_timeout));

    match replica.scheme {
        UpstreamScheme::Http => Ok(UpstreamStream::Plain(tcp)),
        #[cfg(feature = "tls")]
        UpstreamScheme::Https => {
            let server_name = ServerName::try_from(replica.server_name.clone())
                .map_err(|_| format!("invalid TLS server name `{}`", replica.server_name))?;
            let conn = ClientConnection::new(Arc::clone(tls_config), server_name)
                .map_err(|e| format!("TLS connection init failed: {e}"))?;
            let mut tls = StreamOwned::new(conn, tcp);
            tls.conn
                .complete_io(&mut tls.sock)
                .map_err(|e| format!("TLS handshake failed for {}: {e}", replica.raw_url))?;
            Ok(UpstreamStream::Tls(Box::new(tls)))
        }
    }
}

fn read_chunked_body_to_vec(reader: &mut impl BufRead) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line)? == 0 {
            break;
        }
        let hex_part = size_line.trim().split(';').next().unwrap_or("0");
        let chunk_size = usize::from_str_radix(hex_part, 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size"))?;
        if chunk_size == 0 {
            // Drain optional trailing headers until blank line or EOF.
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer)? == 0 {
                    break;
                }
                if trailer.trim_end_matches(&['\r', '\n'][..]).is_empty() {
                    break;
                }
            }
            break;
        }
        let start = out.len();
        out.resize(start + chunk_size, 0);
        reader.read_exact(&mut out[start..])?;
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf);
    }
    Ok(out)
}

fn extract_upstream_usage_from_value(val: &Value) -> Option<(u64, u64, bool)> {
    let obj = val.as_object()?;
    let usage = obj
        .get("usage")
        .or_else(|| obj.get("response").and_then(|r| r.get("usage")))
        .or_else(|| obj.get("message").and_then(|m| m.get("usage")))
        .and_then(|u| u.as_object());

    if let Some(u) = usage {
        if let Some(pt) = u.get("prompt_tokens").and_then(|v| v.as_u64()) {
            if let Some(cached) = u
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
            {
                return Some((pt, cached.min(pt), true));
            }
            if let Some(cached) = u.get("prompt_cache_hit_tokens").and_then(|v| v.as_u64()) {
                return Some((pt, cached.min(pt), true));
            }
            return Some((pt, 0, false));
        }
        if let Some(it) = u.get("input_tokens").and_then(|v| v.as_u64()) {
            if let Some(cached) = u
                .get("input_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
            {
                return Some((it, cached.min(it), true));
            }
            let cache_read = u.get("cache_read_input_tokens").and_then(|v| v.as_u64());
            let cache_write = u.get("cache_creation_input_tokens").and_then(|v| v.as_u64());
            if cache_read.is_some() || cache_write.is_some() {
                let cr = cache_read.unwrap_or(0);
                let cw = cache_write.unwrap_or(0);
                let total = it + cr + cw;
                return Some((total, cr.min(total), true));
            }
            return Some((it, 0, false));
        }
    }

    if let Some(pe) = obj.get("prompt_eval_count").and_then(|v| v.as_u64()) {
        return Some((pe, 0, false));
    }
    None
}

fn inspect_stream_line_usage(line: &[u8], latest: &mut Option<(u64, u64, bool)>) {
    let Ok(s) = std::str::from_utf8(line) else {
        return;
    };
    let trimmed = s.trim();
    if trimmed.is_empty() || (!trimmed.contains("usage") && !trimmed.contains("prompt_eval_count"))
    {
        return;
    }
    let json_part = trimmed.strip_prefix("data:").map(str::trim).unwrap_or(trimmed);
    if !json_part.starts_with('{') {
        return;
    }
    if let Ok(val) = serde_json::from_str::<Value>(json_part) {
        if let Some(u) = extract_upstream_usage_from_value(&val) {
            *latest = Some(u);
        }
    }
}

fn stream_chunked_sse(
    reader: &mut impl BufRead,
    client: &mut TcpStream,
    usage_out: &mut Option<(u64, u64, bool)>,
) -> io::Result<()> {
    let mut buf = [0u8; 8192];
    let mut line_acc: Vec<u8> = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line)? == 0 {
            break;
        }
        let hex_part = size_line.trim().split(';').next().unwrap_or("0");
        let Ok(mut remaining) = usize::from_str_radix(hex_part, 16) else {
            break;
        };
        if remaining == 0 {
            loop {
                let mut trailer = String::new();
                if reader.read_line(&mut trailer)? == 0 {
                    break;
                }
                if trailer.trim_end_matches(&['\r', '\n'][..]).is_empty() {
                    break;
                }
            }
            break;
        }
        while remaining > 0 {
            let to_read = remaining.min(buf.len());
            let n = reader.read(&mut buf[..to_read])?;
            if n == 0 {
                if !line_acc.is_empty() {
                    inspect_stream_line_usage(&line_acc, usage_out);
                }
                return Ok(());
            }
            client.write_all(&buf[..n])?;
            client.flush()?;
            for &b in &buf[..n] {
                if b == b'\n' {
                    inspect_stream_line_usage(&line_acc, usage_out);
                    line_acc.clear();
                } else if line_acc.len() < 65_536 {
                    line_acc.push(b);
                }
            }
            remaining -= n;
        }
        let mut crlf = String::new();
        let _ = reader.read_line(&mut crlf);
    }
    if !line_acc.is_empty() {
        inspect_stream_line_usage(&line_acc, usage_out);
    }
    Ok(())
}

fn join_upstream_path(base_path: &str, req_path: &str) -> String {
    let base = base_path.trim_end_matches('/');
    let mut path = if req_path.starts_with('/') {
        req_path.to_owned()
    } else {
        format!("/{req_path}")
    };
    if base.ends_with("/v1") && (path == "/v1" || path.starts_with("/v1/")) {
        path = path[3..].to_owned();
        if path.is_empty() {
            path = "/".to_owned();
        }
    }
    format!("{base}{path}")
}

struct OtlpSpanRecord {
    span_id_num: u64,
    start_ns: u128,
    end_ns: u128,
    tenant: String,
    protocol: &'static str,
    model: String,
    route: String,
    replica: String,
    auto_healed: bool,
    extracted_count: usize,
    input_tokens: usize,
    sim_cache_hit_ratio: f64,
    est_cost_usd: f64,
    est_savings_usd: f64,
    upstream_prompt_tokens: Option<u64>,
    upstream_cached_tokens: Option<u64>,
    real_upstream_cost_usd: Option<f64>,
    real_upstream_savings_usd: Option<f64>,
    stable_prefix_hash: Option<String>,
    affinity_key: Option<String>,
    http_status: u16,
}

fn unix_time_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn build_otlp_span_payload(service_name: &str, rec: &OtlpSpanRecord) -> Value {
    let raw_trace = rec
        .stable_prefix_hash
        .as_deref()
        .or(rec.affinity_key.as_deref())
        .unwrap_or("");
    let mut trace_id: String = raw_trace
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .take(32)
        .collect();
    while trace_id.len() < 32 {
        trace_id.push('0');
    }
    let span_id = format!("{:016x}", rec.span_id_num.max(1));

    let mut attrs = vec![
        json!({"key": "ctxir.event", "value": {"stringValue": "proxy_request"}}),
        json!({"key": "ctxir.tenant", "value": {"stringValue": rec.tenant}}),
        json!({"key": "gen_ai.system", "value": {"stringValue": rec.protocol}}),
        json!({"key": "gen_ai.request.model", "value": {"stringValue": rec.model}}),
        json!({"key": "http.route", "value": {"stringValue": rec.route}}),
        json!({"key": "http.response.status_code", "value": {"intValue": rec.http_status.to_string()}}),
        json!({"key": "ctxir.target_replica", "value": {"stringValue": rec.replica}}),
        json!({"key": "ctxir.auto_healed", "value": {"boolValue": rec.auto_healed}}),
        json!({"key": "ctxir.extracted_volatile_count", "value": {"intValue": rec.extracted_count.to_string()}}),
        json!({"key": "ctxir.input_tokens", "value": {"intValue": rec.input_tokens.to_string()}}),
        json!({"key": "ctxir.sim_cache_hit_ratio", "value": {"doubleValue": rec.sim_cache_hit_ratio}}),
        json!({"key": "ctxir.est_cost_usd", "value": {"doubleValue": rec.est_cost_usd}}),
        json!({"key": "ctxir.est_savings_usd", "value": {"doubleValue": rec.est_savings_usd}}),
    ];
    if let Some(pt) = rec.upstream_prompt_tokens {
        attrs.push(json!({"key": "ctxir.upstream_prompt_tokens", "value": {"intValue": pt.to_string()}}));
    }
    if let Some(ct) = rec.upstream_cached_tokens {
        attrs.push(json!({"key": "ctxir.upstream_cached_tokens", "value": {"intValue": ct.to_string()}}));
    }
    if let Some(rc) = rec.real_upstream_cost_usd {
        attrs.push(json!({"key": "ctxir.real_upstream_cost_usd", "value": {"doubleValue": rc}}));
    }
    if let Some(rs) = rec.real_upstream_savings_usd {
        attrs.push(json!({"key": "ctxir.real_upstream_savings_usd", "value": {"doubleValue": rs}}));
    }
    if let Some(ref sp) = rec.stable_prefix_hash {
        attrs.push(json!({"key": "ctxir.stable_prefix_hash", "value": {"stringValue": sp}}));
    }
    if let Some(ref ak) = rec.affinity_key {
        attrs.push(json!({"key": "ctxir.affinity_key", "value": {"stringValue": ak}}));
    }

    let status_code = if rec.http_status < 500 { 1 } else { 2 };
    json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    {"key": "service.name", "value": {"stringValue": service_name}}
                ]
            },
            "scopeSpans": [{
                "scope": {"name": "ctxir.proxy", "version": env!("CARGO_PKG_VERSION")},
                "spans": [{
                    "traceId": trace_id,
                    "spanId": span_id,
                    "name": "ctxir.proxy_request",
                    "kind": 3,
                    "startTimeUnixNano": rec.start_ns.to_string(),
                    "endTimeUnixNano": rec.end_ns.max(rec.start_ns).to_string(),
                    "attributes": attrs,
                    "status": {"code": status_code}
                }]
            }]
        }]
    })
}

fn export_otlp_span_once(
    target: &ParsedUpstream,
    otlp_path: &str,
    otlp_headers: &[(String, String)],
    body_bytes: &[u8],
    #[cfg(feature = "tls")] tls_config: &Arc<ClientConfig>,
) -> bool {
    let mut stream = match connect_upstream(
        target,
        Some(Duration::from_secs(2)),
        Duration::from_secs(5),
        #[cfg(feature = "tls")]
        tls_config,
    ) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let mut head = format!(
        "POST {otlp_path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccept-Encoding: identity\r\nConnection: close\r\n",
        target.host_header,
        body_bytes.len()
    );
    for (k, v) in otlp_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    if stream.write_all(head.as_bytes()).is_err()
        || stream.write_all(body_bytes).is_err()
        || stream.flush().is_err()
    {
        return false;
    }
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    if reader.read_line(&mut status_line).unwrap_or(0) == 0 {
        return false;
    }
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    (200..300).contains(&code)
}

struct TenantRateLimiter {
    buckets: HashMap<String, (f64, Instant)>,
}

impl TenantRateLimiter {
    fn new() -> Self {
        Self {
            buckets: HashMap::new(),
        }
    }

    fn check_with_limits(&mut self, tenant: &str, rpm: u32, burst: u32) -> Result<u32, u64> {
        let cap = (if burst > 0 { burst } else { rpm }).max(1) as f64;
        let rate_per_sec = (rpm as f64) / 60.0;
        let now = Instant::now();
        if !self.buckets.contains_key(tenant) && self.buckets.len() >= 4096 {
            if let Some(oldest_key) = self
                .buckets
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| k.clone())
            {
                self.buckets.remove(&oldest_key);
            }
        }
        let entry = self
            .buckets
            .entry(tenant.to_owned())
            .or_insert((cap, now));
        let elapsed = now.saturating_duration_since(entry.1).as_secs_f64();
        entry.0 = (entry.0 + elapsed * rate_per_sec).min(cap);
        entry.1 = now;
        if entry.0 >= 1.0 {
            entry.0 -= 1.0;
            Ok(entry.0.floor() as u32)
        } else {
            let needed = 1.0 - entry.0;
            let wait_secs = (needed / rate_per_sec).ceil().max(1.0) as u64;
            Err(wait_secs)
        }
    }
}

fn extract_tenant_key(headers: &[(String, String)]) -> String {
    for target in ["x-ctxir-tenant", "x-tenant-id"] {
        if let Some((_, v)) = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(target))
        {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
    }
    for auth_hdr in ["authorization", "x-api-key"] {
        if let Some((_, v)) = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(auth_hdr))
        {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                let mut h = DefaultHasher::new();
                trimmed.hash(&mut h);
                return format!("key-{:016x}", h.finish());
            }
        }
    }
    "default".to_owned()
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let len_diff = (a.len() ^ b.len()) as u64;
    let max_len = a.len().max(b.len());
    let mut diff = 0u8;
    for i in 0..max_len {
        let x = *a.get(i).unwrap_or(&0);
        let y = *b.get(i).unwrap_or(&0);
        diff |= x ^ y;
    }
    len_diff == 0 && diff == 0
}

fn verify_proxy_auth(expected_key: &str, headers: &[(String, String)]) -> bool {
    let expected = expected_key.as_bytes();
    if let Some((_, v)) = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("x-ctxir-api-key"))
    {
        if constant_time_eq(v.trim().as_bytes(), expected) {
            return true;
        }
    }
    if let Some((_, v)) = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("authorization"))
    {
        let trimmed = v.trim();
        let token = trimmed
            .strip_prefix("Bearer ")
            .or_else(|| trimmed.strip_prefix("bearer "))
            .unwrap_or(trimmed);
        if constant_time_eq(token.as_bytes(), expected) {
            return true;
        }
    }
    false
}

fn current_utc_day_and_remaining_secs() -> (u64, u64) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let day = secs / 86_400;
    let remaining = (86_400 - (secs % 86_400)).max(1);
    (day, remaining)
}

struct QuotaStateSnapshot {
    day_epoch: u64,
    usage: BTreeMap<String, u64>,
    cost_usd: BTreeMap<String, f64>,
    savings_usd: BTreeMap<String, f64>,
}

struct QuotaConsumption {
    tokens_used: u64,
    tokens_remaining: u64,
    cost_used_usd: f64,
    savings_used_usd: f64,
    budget_remaining_usd: f64,
    rolled: bool,
}

enum QuotaRejection {
    TokenQuota {
        used: u64,
        retry_after: u64,
    },
    BudgetCap {
        spent_usd: f64,
        retry_after: u64,
    },
}

struct TenantDailyTokenQuota {
    day_epoch: u64,
    usage: BTreeMap<String, u64>,
    cost_usd: BTreeMap<String, f64>,
    savings_usd: BTreeMap<String, f64>,
    state_file: Option<String>,
}

impl TenantDailyTokenQuota {
    fn new(state_file: Option<String>) -> Result<Self, String> {
        let (today, _) = current_utc_day_and_remaining_secs();
        let mut usage = BTreeMap::new();
        let mut cost_usd = BTreeMap::new();
        let mut savings_usd = BTreeMap::new();
        if let Some(ref path) = state_file {
            if Path::new(path).is_file() {
                let raw = std::fs::read_to_string(path)
                    .map_err(|e| format!("failed to read state file `{path}`: {e}"))?;
                let parsed: Value = serde_json::from_str(&raw)
                    .map_err(|e| format!("invalid JSON in state file `{path}`: {e}"))?;
                let saved_day = parsed.get("day_epoch").and_then(|v| v.as_u64());
                if saved_day == Some(today) {
                    if let Some(map) = parsed
                        .get("tenant_tokens_today")
                        .and_then(|v| v.as_object())
                    {
                        for (tenant, val) in map {
                            if let Some(n) = val.as_u64() {
                                if usage.len() < 4096 {
                                    usage.insert(tenant.clone(), n);
                                }
                            }
                        }
                    }
                    if let Some(map) = parsed
                        .get("tenant_cost_usd_today")
                        .and_then(|v| v.as_object())
                    {
                        for (tenant, val) in map {
                            if let Some(f) = val.as_f64() {
                                if f >= 0.0 && cost_usd.len() < 4096 {
                                    cost_usd.insert(tenant.clone(), round_usd(f));
                                }
                            }
                        }
                    }
                    if let Some(map) = parsed
                        .get("tenant_savings_usd_today")
                        .and_then(|v| v.as_object())
                    {
                        for (tenant, val) in map {
                            if let Some(f) = val.as_f64() {
                                if f >= 0.0 && savings_usd.len() < 4096 {
                                    savings_usd.insert(tenant.clone(), round_usd(f));
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            day_epoch: today,
            usage,
            cost_usd,
            savings_usd,
            state_file,
        })
    }

    fn full_snapshot(&self) -> QuotaStateSnapshot {
        let (today, _) = current_utc_day_and_remaining_secs();
        if today != self.day_epoch {
            QuotaStateSnapshot {
                day_epoch: today,
                usage: BTreeMap::new(),
                cost_usd: BTreeMap::new(),
                savings_usd: BTreeMap::new(),
            }
        } else {
            QuotaStateSnapshot {
                day_epoch: self.day_epoch,
                usage: self.usage.clone(),
                cost_usd: self.cost_usd.clone(),
                savings_usd: self.savings_usd.clone(),
            }
        }
    }

    fn persist(&self) {
        let Some(ref path) = self.state_file else {
            return;
        };
        let p = Path::new(path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let payload = json!({
            "version": 2,
            "day_epoch": self.day_epoch,
            "tenant_tokens_today": self.usage,
            "tenant_cost_usd_today": self.cost_usd,
            "tenant_savings_usd_today": self.savings_usd,
        });
        let Ok(bytes) = serde_json::to_vec(&payload) else {
            return;
        };
        let tmp_path = format!("{path}.tmp.{}", std::process::id());
        if std::fs::write(&tmp_path, &bytes).is_ok() && std::fs::rename(&tmp_path, path).is_err() {
            let _ = std::fs::write(path, &bytes);
            let _ = std::fs::remove_file(&tmp_path);
        }
    }

    fn rollover_if_needed(&mut self) -> (u64, bool) {
        let (today, secs_left) = current_utc_day_and_remaining_secs();
        if today != self.day_epoch {
            self.day_epoch = today;
            self.usage.clear();
            self.cost_usd.clear();
            self.savings_usd.clear();
            (secs_left, true)
        } else {
            (secs_left, false)
        }
    }

    /// Atomically enforce optional daily token quota AND optional daily USD spend cap,
    /// then record cost & KV-cache savings and persist once.
    fn try_consume_usage(
        &mut self,
        tenant: &str,
        tokens: u64,
        daily_token_limit: u64,
        cost_delta: f64,
        savings_delta: f64,
        daily_budget_usd: f64,
    ) -> Result<QuotaConsumption, QuotaRejection> {
        let (secs_left, rolled) = self.rollover_if_needed();
        let cur_tokens = self.usage.get(tenant).copied().unwrap_or(0);
        let next_tokens = cur_tokens.saturating_add(tokens);
        if daily_token_limit > 0 && next_tokens > daily_token_limit {
            return Err(QuotaRejection::TokenQuota {
                used: cur_tokens,
                retry_after: secs_left,
            });
        }
        let cur_cost = self.cost_usd.get(tenant).copied().unwrap_or(0.0);
        let next_cost = round_usd(cur_cost + cost_delta.max(0.0));
        if daily_budget_usd > 0.0 && next_cost > daily_budget_usd + 1e-9 {
            return Err(QuotaRejection::BudgetCap {
                spent_usd: cur_cost,
                retry_after: secs_left,
            });
        }
        let cur_sav = self.savings_usd.get(tenant).copied().unwrap_or(0.0);
        let next_sav = round_usd(cur_sav + savings_delta.max(0.0));
        if daily_token_limit > 0 && (self.usage.len() < 4096 || self.usage.contains_key(tenant)) {
            self.usage.insert(tenant.to_owned(), next_tokens);
        }
        if self.cost_usd.len() < 4096 || self.cost_usd.contains_key(tenant) {
            self.cost_usd.insert(tenant.to_owned(), next_cost);
            self.savings_usd.insert(tenant.to_owned(), next_sav);
        }
        self.persist();
        Ok(QuotaConsumption {
            tokens_used: if daily_token_limit > 0 {
                next_tokens
            } else {
                cur_tokens
            },
            tokens_remaining: daily_token_limit.saturating_sub(next_tokens),
            cost_used_usd: next_cost,
            savings_used_usd: next_sav,
            budget_remaining_usd: if daily_budget_usd > 0.0 {
                round_usd((daily_budget_usd - next_cost).max(0.0))
            } else {
                0.0
            },
            rolled,
        })
    }
}

struct WebhookEventRecord {
    event_type: &'static str,
    payload: Value,
}

fn deliver_webhook_once(
    target: &ParsedUpstream,
    webhook_path: &str,
    webhook_secret: Option<&str>,
    event_type: &str,
    body_bytes: &[u8],
    #[cfg(feature = "tls")] tls_config: &Arc<ClientConfig>,
) -> bool {
    let mut stream = match connect_upstream(
        target,
        Some(Duration::from_secs(2)),
        Duration::from_secs(5),
        #[cfg(feature = "tls")]
        tls_config,
    ) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let mut head = format!(
        "POST {webhook_path} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Ctxir-Event: {event_type}\r\nAccept-Encoding: identity\r\nConnection: close\r\n",
        target.host_header,
        body_bytes.len()
    );
    if let Some(secret) = webhook_secret {
        let sig = hmac_sha256_hex(secret.as_bytes(), body_bytes);
        head.push_str(&format!("X-Ctxir-Signature-256: sha256={sig}\r\n"));
    }
    head.push_str("\r\n");
    if stream.write_all(head.as_bytes()).is_err()
        || stream.write_all(body_bytes).is_err()
        || stream.flush().is_err()
    {
        return false;
    }
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    if reader.read_line(&mut status_line).unwrap_or(0) == 0 {
        return false;
    }
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    (200..300).contains(&code)
}

struct SharedState {
    config: ProxyConfig,
    pricing_profile: &'static str,
    upstreams: Vec<ParsedUpstream>,
    custom_ca_loaded: bool,
    otlp_enabled: bool,
    otlp_tx: Option<SyncSender<Option<OtlpSpanRecord>>>,
    webhook_enabled: bool,
    webhook_tx: Option<SyncSender<Option<WebhookEventRecord>>>,
    audit_log: Option<Mutex<BufWriter<File>>>,
    next_span_id: AtomicU64,
    policy: RwLock<Option<PolicyConfig>>,
    rate_limiter: Mutex<TenantRateLimiter>,
    daily_quota: Mutex<TenantDailyTokenQuota>,
    #[cfg(feature = "tls")]
    tls_config: Arc<ClientConfig>,
    simulator: Mutex<PrefixCacheSimulator>,
    diff_healer: Mutex<PrefixDiffHealer>,
    prefix_scheduler: PrefixAffinityScheduler,
    fallback_upstream: Option<ParsedUpstream>,
    metrics: Mutex<ProxyMetrics>,
}

impl SharedState {
    fn has_policy(&self) -> bool {
        self.policy
            .read()
            .map(|g| g.is_some())
            .unwrap_or(false)
    }

    fn resolve_model_cost(
        &self,
        model: &str,
        cached_tokens: usize,
        prefill_tokens: usize,
        default_cost: f64,
        default_savings: f64,
    ) -> (f64, f64) {
        if let Ok(guard) = self.policy.read() {
            if let Some(ref p) = *guard {
                if let Some(override_rate) = p.resolve_model_pricing(model) {
                    return override_rate.compute_cost_and_savings(cached_tokens, prefill_tokens);
                }
            }
        }
        (default_cost, default_savings)
    }

    fn write_audit(&self, event: &str, details: Value) {
        let Some(ref log_mutex) = self.audit_log else {
            return;
        };
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let mut obj = Map::new();
        obj.insert("timestamp_unix_ms".to_owned(), Value::from(ts_ms));
        obj.insert("event".to_owned(), Value::from(event));
        obj.insert(
            "service".to_owned(),
            Value::from(self.config.otlp_service_name.as_str()),
        );
        obj.insert("version".to_owned(), Value::from(env!("CARGO_PKG_VERSION")));
        if let Value::Object(dmap) = details {
            for (k, v) in dmap {
                obj.insert(k, v);
            }
        }
        if let Ok(line) = serde_json::to_string(&Value::Object(obj)) {
            if let Ok(mut w) = log_mutex.lock() {
                if writeln!(w, "{line}").is_ok() && w.flush().is_ok() {
                    if let Ok(mut m) = self.metrics.lock() {
                        m.record_audit_event();
                    }
                }
            }
        }
    }

    fn resolve_policy(&self, tenant: &str) -> ResolvedTenantPolicy {
        if let Ok(guard) = self.policy.read() {
            if let Some(ref p) = *guard {
                return p.resolve(
                    tenant,
                    self.config.rate_limit_rpm,
                    self.config.rate_limit_burst,
                    self.config.tenant_daily_tokens,
                    self.config.tenant_daily_budget_usd,
                );
            }
        }
        ResolvedTenantPolicy {
            rpm: self.config.rate_limit_rpm,
            burst: self.config.rate_limit_burst,
            daily_tokens: self.config.tenant_daily_tokens,
            daily_budget_usd: self.config.tenant_daily_budget_usd,
            allowed_models: Vec::new(),
        }
    }

    fn admin_policy_json(&self) -> Value {
        let (policy_reloads, policy_reload_errors) = self
            .metrics
            .lock()
            .map(|m| (m.policy_reloads, m.policy_reload_errors))
            .unwrap_or((0, 0));
        let (policy_loaded, default_json, tenants_json, model_pricing_json) =
            if let Ok(guard) = self.policy.read() {
                if let Some(ref p) = *guard {
                    let mut tmap = Map::new();
                    for (tid, tier) in &p.tenants {
                        tmap.insert(tid.clone(), tier.to_json());
                    }
                    let mut mp_map = Map::new();
                    for (pat, rate) in &p.model_pricing {
                        mp_map.insert(pat.clone(), rate.to_json());
                    }
                    (
                        true,
                        p.default.to_json(),
                        Value::Object(tmap),
                        Value::Object(mp_map),
                    )
                } else {
                    (
                        false,
                        Value::Null,
                        Value::Object(Map::new()),
                        Value::Object(Map::new()),
                    )
                }
            } else {
                (
                    false,
                    Value::Null,
                    Value::Object(Map::new()),
                    Value::Object(Map::new()),
                )
            };
        json!({
            "policy_loaded": policy_loaded,
            "policy_watch_enabled": self.config.policy_file.is_some() && self.config.policy_watch_interval_ms > 0,
            "pricing_profile": self.pricing_profile,
            "policy_reloads": policy_reloads,
            "policy_reload_errors": policy_reload_errors,
            "global_defaults": {
                "rpm": self.config.rate_limit_rpm,
                "burst": self.config.rate_limit_burst,
                "daily_tokens": self.config.tenant_daily_tokens,
                "daily_budget_usd": self.config.tenant_daily_budget_usd,
            },
            "default": default_json,
            "tenants": tenants_json,
            "model_pricing": model_pricing_json,
        })
    }

    fn admin_tenants_json(&self) -> Value {
        let snap = self
            .daily_quota
            .lock()
            .map(|q| q.full_snapshot())
            .unwrap_or_else(|_| QuotaStateSnapshot {
                day_epoch: current_utc_day_and_remaining_secs().0,
                usage: BTreeMap::new(),
                cost_usd: BTreeMap::new(),
                savings_usd: BTreeMap::new(),
            });
        let mut all_ids: std::collections::BTreeSet<String> = snap.usage.keys().cloned().collect();
        all_ids.extend(snap.cost_usd.keys().cloned());
        if let Ok(guard) = self.policy.read() {
            if let Some(ref p) = *guard {
                for tid in p.tenants.keys() {
                    all_ids.insert(tid.clone());
                }
            }
        }
        let mut rows = Vec::with_capacity(all_ids.len());
        let mut total_cost = 0.0f64;
        let mut total_savings = 0.0f64;
        for tid in all_ids {
            let resolved = self.resolve_policy(&tid);
            let used = snap.usage.get(&tid).copied().unwrap_or(0);
            let cost = round_usd(snap.cost_usd.get(&tid).copied().unwrap_or(0.0));
            let saved = round_usd(snap.savings_usd.get(&tid).copied().unwrap_or(0.0));
            total_cost += cost;
            total_savings += saved;
            let (remaining, utilization) = if resolved.daily_tokens > 0 {
                let rem = resolved.daily_tokens.saturating_sub(used);
                let ratio =
                    (((used as f64) / (resolved.daily_tokens as f64)) * 10_000.0).round() / 10_000.0;
                (Value::from(rem), Value::from(ratio))
            } else {
                (Value::Null, Value::Null)
            };
            let (budget_rem, budget_util) = if resolved.daily_budget_usd > 0.0 {
                let rem = round_usd((resolved.daily_budget_usd - cost).max(0.0));
                let ratio =
                    ((cost / resolved.daily_budget_usd) * 10_000.0).round() / 10_000.0;
                (Value::from(rem), Value::from(ratio))
            } else {
                (Value::Null, Value::Null)
            };
            rows.push(json!({
                "tenant": tid,
                "tokens_used_today": used,
                "daily_tokens_limit": resolved.daily_tokens,
                "tokens_remaining_today": remaining,
                "quota_utilization_ratio": utilization,
                "estimated_cost_usd_today": cost,
                "estimated_savings_usd_today": saved,
                "daily_budget_usd_limit": resolved.daily_budget_usd,
                "budget_remaining_usd_today": budget_rem,
                "budget_utilization_ratio": budget_util,
                "rpm_limit": resolved.rpm,
                "burst_limit": resolved.burst,
                "allowed_models": resolved.allowed_models,
            }));
        }
        json!({
            "utc_day_epoch": snap.day_epoch,
            "state_file_enabled": self.config.state_file.is_some(),
            "tenant_count": rows.len(),
            "total_estimated_cost_usd_today": round_usd(total_cost),
            "total_estimated_savings_usd_today": round_usd(total_savings),
            "tenants": rows,
        })
    }

    fn reload_policy_from_disk(&self, source: &str) -> Result<(usize, u64), String> {
        let Some(ref path) = self.config.policy_file else {
            return Err("no --policy-file configured".to_owned());
        };
        let new_policy = match PolicyConfig::from_json_file(path) {
            Ok(p) => p,
            Err(e) => {
                if let Ok(mut m) = self.metrics.lock() {
                    m.record_policy_reload_error();
                }
                return Err(e);
            }
        };
        let tenants_count = new_policy.tenants.len();
        if let Ok(mut guard) = self.policy.write() {
            *guard = Some(new_policy);
        }
        let reload_count = self
            .metrics
            .lock()
            .map(|mut m| m.record_policy_reloaded())
            .unwrap_or(1);
        self.emit_webhook(
            "policy_reloaded",
            json!({
                "source": source,
                "tenants_count": tenants_count,
                "reload_count": reload_count,
            }),
        );
        self.write_audit(
            "policy_reloaded",
            json!({
                "source": source,
                "tenants_count": tenants_count,
                "reload_count": reload_count,
            }),
        );
        Ok((tenants_count, reload_count))
    }

    fn emit_webhook(&self, event_type: &'static str, data: Value) {
        let Some(ref tx) = self.webhook_tx else {
            return;
        };
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let payload = json!({
            "event": event_type,
            "timestamp_unix_ms": ts_ms,
            "service": self.config.otlp_service_name,
            "version": env!("CARGO_PKG_VERSION"),
            "data": data,
        });
        let _ = tx.try_send(Some(WebhookEventRecord {
            event_type,
            payload,
        }));
    }
}

fn probe_upstream_once(
    replica: &ParsedUpstream,
    health_path: &str,
    #[cfg(feature = "tls")] tls_config: &Arc<ClientConfig>,
) -> bool {
    let probe_timeout = Duration::from_millis(500);
    let io_timeout = Duration::from_secs(2);
    let mut stream = match connect_upstream(
        replica,
        Some(probe_timeout),
        io_timeout,
        #[cfg(feature = "tls")]
        tls_config,
    ) {
        Ok(s) => s,
        Err(_) => return false,
    };
    if health_path.is_empty() {
        return true;
    }
    let path = join_upstream_path(&replica.base_path, health_path);
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {}\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n",
        replica.host_header
    );
    if stream.write_all(req.as_bytes()).is_err() || stream.flush().is_err() {
        return false;
    }
    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    if reader.read_line(&mut status_line).unwrap_or(0) == 0 {
        return false;
    }
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    status_code < 500
}

fn write_simple_response_with_conn(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    extra_headers: &[(String, String)],
    body: &[u8],
    keep_alive: bool,
) -> io::Result<()> {
    let conn_hdr = if keep_alive {
        "Connection: keep-alive\r\nKeep-Alive: timeout=5, max=128\r\n"
    } else {
        "Connection: close\r\n"
    };
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{conn_hdr}",
        body.len()
    );
    for (k, v) in extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_simple_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    extra_headers: &[(String, String)],
    body: &[u8],
) -> io::Result<()> {
    write_simple_response_with_conn(stream, status, reason, content_type, extra_headers, body, false)
}

struct ParsedHttpRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    keep_alive: bool,
}

fn read_http_request_buffered(
    reader: &mut BufReader<TcpStream>,
    write_stream: &mut TcpStream,
    max_body_bytes: usize,
    is_idle_keepalive: bool,
) -> Result<Option<ParsedHttpRequest>, (u16, String)> {
    let mut req_line = String::new();
    match reader.read_line(&mut req_line) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(e)
            if is_idle_keepalive
                && matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::ConnectionReset
                        | io::ErrorKind::ConnectionAborted
                        | io::ErrorKind::UnexpectedEof
                ) =>
        {
            return Ok(None);
        }
        Err(e) => return Err((400, format!("failed reading request line: {e}"))),
    }

    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err((400, "malformed HTTP request line".to_owned()));
    }
    let method = parts[0].to_owned();
    let path = parts[1].to_owned();
    let http_version = parts.get(2).copied().unwrap_or("HTTP/1.1");

    let mut headers = Vec::new();
    let mut header_bytes = req_line.len();
    let mut content_length: usize = 0;
    let mut is_chunked = false;
    let mut expect_continue = false;
    let mut conn_header: Option<String> = None;

    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| (400, format!("failed reading headers: {e}")))?;
        if n == 0 {
            break;
        }
        header_bytes += n;
        if header_bytes > MAX_HEADER_BYTES {
            return Err((431, "request headers too large".to_owned()));
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = val
                    .parse::<usize>()
                    .map_err(|_| (400, "invalid Content-Length header".to_owned()))?;
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if key.eq_ignore_ascii_case("expect")
                && val.to_ascii_lowercase().contains("100-continue")
            {
                expect_continue = true;
            } else if key.eq_ignore_ascii_case("connection") {
                conn_header = Some(val.to_ascii_lowercase());
            }
            headers.push((key, val));
        }
    }

    if content_length > max_body_bytes {
        return Err((413, "request body exceeds max_body_bytes limit".to_owned()));
    }

    if expect_continue {
        let _ = write_stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = write_stream.flush();
    }

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut size_line = String::new();
            reader
                .read_line(&mut size_line)
                .map_err(|e| (400, format!("chunked read error: {e}")))?;
            let hex_part = size_line.trim().split(';').next().unwrap_or("0");
            let chunk_size = usize::from_str_radix(hex_part, 16)
                .map_err(|_| (400, "invalid chunk size".to_owned()))?;
            if chunk_size == 0 {
                loop {
                    let mut trailer = String::new();
                    if reader.read_line(&mut trailer).unwrap_or(0) == 0 || trailer.trim().is_empty()
                    {
                        break;
                    }
                }
                break;
            }
            if body.len() + chunk_size > max_body_bytes {
                return Err((413, "chunked body exceeds max_body_bytes limit".to_owned()));
            }
            let mut buf = vec![0u8; chunk_size];
            reader
                .read_exact(&mut buf)
                .map_err(|e| (400, format!("truncated chunk body: {e}")))?;
            body.extend_from_slice(&buf);
            let mut crlf = String::new();
            let _ = reader.read_line(&mut crlf);
        }
    } else if content_length > 0 {
        body.resize(content_length, 0);
        reader
            .read_exact(&mut body)
            .map_err(|e| (400, format!("truncated request body: {e}")))?;
    }

    let keep_alive = match conn_header.as_deref() {
        Some(v) if v.contains("close") => false,
        Some(v) if v.contains("keep-alive") => true,
        _ => http_version.eq_ignore_ascii_case("HTTP/1.1"),
    };

    Ok(Some(ParsedHttpRequest {
        method,
        path,
        headers,
        body,
        keep_alive,
    }))
}

#[cfg(test)]
fn read_http_request(
    stream: &TcpStream,
    max_body_bytes: usize,
) -> Result<Option<ParsedHttpRequest>, (u16, String)> {
    let reader_stream = stream
        .try_clone()
        .map_err(|e| (500, format!("stream clone failed: {e}")))?;
    let mut write_stream = stream
        .try_clone()
        .map_err(|e| (500, format!("stream clone failed: {e}")))?;
    let mut reader = BufReader::new(reader_stream);
    read_http_request_buffered(&mut reader, &mut write_stream, max_body_bytes, false)
}

fn cors_headers_for(origin: Option<&str>, is_preflight: bool) -> Vec<(String, String)> {
    let Some(orig) = origin else {
        return Vec::new();
    };
    let clean: String = orig.trim().chars().filter(|c| *c != '\r' && *c != '\n').collect();
    if clean.is_empty() {
        return Vec::new();
    }
    let mut hdrs = vec![
        ("Access-Control-Allow-Origin".to_owned(), clean),
        (
            "Access-Control-Expose-Headers".to_owned(),
            CORS_EXPOSE_HEADERS.to_owned(),
        ),
    ];
    if is_preflight {
        hdrs.push((
            "Access-Control-Allow-Methods".to_owned(),
            CORS_ALLOW_METHODS.to_owned(),
        ));
        hdrs.push((
            "Access-Control-Allow-Headers".to_owned(),
            CORS_ALLOW_HEADERS.to_owned(),
        ));
        hdrs.push(("Access-Control-Max-Age".to_owned(), "600".to_owned()));
    }
    hdrs
}

fn handle_connection(client: TcpStream, state: Arc<SharedState>) {
    const MAX_KEEPALIVE_REQUESTS: usize = 128;
    let timeout = Duration::from_secs(state.config.timeout_secs);
    let idle_ka_timeout = Duration::from_secs(5);
    let _ = client.set_write_timeout(Some(timeout));
    let Ok(mut write_stream) = client.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(client);

    for req_idx in 0..MAX_KEEPALIVE_REQUESTS {
        let is_idle = req_idx > 0;
        let _ = reader
            .get_ref()
            .set_read_timeout(Some(if is_idle { idle_ka_timeout } else { timeout }));
        let parsed = match read_http_request_buffered(
            &mut reader,
            &mut write_stream,
            state.config.max_body_bytes,
            is_idle,
        ) {
            Ok(Some(req)) => req,
            Ok(None) => break,
            Err((code, msg)) => {
                if let Ok(mut m) = state.metrics.lock() {
                    m.record_error();
                }
                let err_json = json!({"error": msg}).to_string();
                let _ = write_simple_response(
                    &mut write_stream,
                    code,
                    "Bad Request",
                    "application/json",
                    &[],
                    err_json.as_bytes(),
                );
                break;
            }
        };
        let _ = reader.get_ref().set_read_timeout(Some(timeout));
        let allow_ka = parsed.keep_alive && (req_idx + 1 < MAX_KEEPALIVE_REQUESTS);
        let Ok(req_stream) = write_stream.try_clone() else {
            break;
        };
        let mut stay_open = false;
        handle_single_request(req_stream, &state, parsed, allow_ka, &mut stay_open);
        if !stay_open {
            break;
        }
    }
}

fn handle_single_request(
    mut client: TcpStream,
    state: &Arc<SharedState>,
    req: ParsedHttpRequest,
    keep_alive: bool,
    stay_open: &mut bool,
) {
    let req_start_ns = unix_time_nanos();
    let timeout = Duration::from_secs(state.config.timeout_secs);
    let ParsedHttpRequest {
        method,
        path,
        headers,
        body: raw_body,
        ..
    } = req;

    let clean_path = path.split('?').next().unwrap_or(&path);
    let cors_origin = state.config.cors_allow_origin.as_deref();
    if method == "OPTIONS" && cors_origin.is_some() {
        let preflight = cors_headers_for(cors_origin, true);
        if write_simple_response_with_conn(
            &mut client,
            204,
            "No Content",
            "text/plain",
            &preflight,
            b"",
            keep_alive,
        )
        .is_ok()
        {
            *stay_open = keep_alive;
        }
        return;
    }

    if method == "GET" && clean_path == "/openapi.json" {
        let hdrs = cors_headers_for(cors_origin, false);
        let spec_bytes = match serde_json::from_str::<Value>(OPENAPI_JSON) {
            Ok(mut v) => {
                if let Some(info) = v.get_mut("info").and_then(|i| i.as_object_mut()) {
                    info.insert(
                        "version".to_owned(),
                        Value::String(env!("CARGO_PKG_VERSION").to_owned()),
                    );
                }
                serde_json::to_vec_pretty(&v).unwrap_or_else(|_| OPENAPI_JSON.as_bytes().to_vec())
            }
            Err(_) => OPENAPI_JSON.as_bytes().to_vec(),
        };
        if write_simple_response_with_conn(
            &mut client,
            200,
            "OK",
            "application/json",
            &hdrs,
            &spec_bytes,
            keep_alive,
        )
        .is_ok()
        {
            *stay_open = keep_alive;
        }
        return;
    }

    if method == "GET" && (clean_path == "/" || clean_path == "/ui") {
        let ui_headers = vec![
            ("Content-Security-Policy".to_owned(), DASHBOARD_CSP.to_owned()),
            ("X-Content-Type-Options".to_owned(), "nosniff".to_owned()),
            ("X-Frame-Options".to_owned(), "DENY".to_owned()),
        ];
        let _ = write_simple_response(
            &mut client,
            200,
            "OK",
            "text/html; charset=utf-8",
            &ui_headers,
            DASHBOARD_HTML.as_bytes(),
        );
        return;
    }

    if method == "POST" && clean_path == "/ui/inspect" {
        if let Some(ref expected_key) = state.config.proxy_api_key {
            if !verify_proxy_auth(expected_key, &headers) {
                if let Ok(mut m) = state.metrics.lock() {
                    m.record_unauthorized();
                }
                let auth_hdrs = vec![(
                    "WWW-Authenticate".to_owned(),
                    "Bearer realm=\"ctxir-proxy\"".to_owned(),
                )];
                let err = json!({"error": "unauthorized: valid X-Ctxir-Api-Key or Bearer token required"}).to_string();
                let _ = write_simple_response(
                    &mut client,
                    401,
                    "Unauthorized",
                    "application/json",
                    &auth_hdrs,
                    err.as_bytes(),
                );
                return;
            }
        }
        let envelope: Value = match serde_json::from_slice(&raw_body) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({"error": format!("invalid inspect payload: {e}")}).to_string();
                let _ = write_simple_response(
                    &mut client,
                    400,
                    "Bad Request",
                    "application/json",
                    &[],
                    err.as_bytes(),
                );
                return;
            }
        };
        let target_path = envelope
            .get("path")
            .and_then(|v| v.as_str())
            .unwrap_or("/v1/chat/completions");
        let Some(body_val) = envelope.get("body").filter(|v| v.is_object()) else {
            let err = json!({"error": "`body` must be a JSON object"}).to_string();
            let _ = write_simple_response(
                &mut client,
                400,
                "Bad Request",
                "application/json",
                &[],
                err.as_bytes(),
            );
            return;
        };
        let mut inspect_cfg = state.config.clone();
        inspect_cfg.strict_lint = false;
        if let Some(n) = envelope.get("compact_tool_chars").and_then(|v| v.as_u64()) {
            inspect_cfg.compact_tool_chars = n as usize;
        } else if envelope
            .get("compact_preview")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            && inspect_cfg.compact_tool_chars == 0
        {
            inspect_cfg.compact_tool_chars = 400;
        }
        if let Some(n) = envelope.get("compact_above_tokens").and_then(|v| v.as_u64()) {
            inspect_cfg.compact_above_tokens = n as usize;
        }
        let mut temp_sim = PrefixCacheSimulator::new(500_000, PricingModel::vllm_cluster());
        match heal_proxy_payload(target_path, body_val, &mut temp_sim, &inspect_cfg) {
            Ok(Some(outcome)) => {
                let extra_map: Map<String, Value> = outcome
                    .extra_upstream_headers
                    .into_iter()
                    .map(|(k, v)| (k, Value::String(v)))
                    .collect();
                let resp = json!({
                    "path": target_path,
                    "provider": outcome.protocol,
                    "auto_healed": outcome.extracted_volatile_count > 0,
                    "extracted_volatile_lines": outcome.extracted_volatile_lines,
                    "compacted_tools_count": outcome.compacted_tools_count,
                    "compacted_chars_saved": outcome.compacted_chars_saved,
                    "stable_prefix_hash": outcome.stable_prefix_hash,
                    "extra_upstream_headers": extra_map,
                    "healed_payload": outcome.body,
                })
                .to_string();
                let resp_hdrs = cors_headers_for(cors_origin, false);
                let _ = write_simple_response(
                    &mut client,
                    200,
                    "OK",
                    "application/json",
                    &resp_hdrs,
                    resp.as_bytes(),
                );
            }
            Ok(None) => {
                let err = json!({"error": format!("unsupported inspect route or payload for `{target_path}`")}).to_string();
                let _ = write_simple_response(
                    &mut client,
                    400,
                    "Bad Request",
                    "application/json",
                    &[],
                    err.as_bytes(),
                );
            }
            Err(msg) => {
                let err = json!({"error": msg}).to_string();
                let _ = write_simple_response(
                    &mut client,
                    400,
                    "Bad Request",
                    "application/json",
                    &[],
                    err.as_bytes(),
                );
            }
        }
        return;
    }

    if method == "GET" && (clean_path == "/admin/policy" || clean_path == "/admin/tenants") {
        if let Some(ref expected_key) = state.config.proxy_api_key {
            if !verify_proxy_auth(expected_key, &headers) {
                if let Ok(mut m) = state.metrics.lock() {
                    m.record_unauthorized();
                }
                let mut auth_hdrs = cors_headers_for(cors_origin, false);
                auth_hdrs.push((
                    "WWW-Authenticate".to_owned(),
                    "Bearer realm=\"ctxir-proxy\"".to_owned(),
                ));
                let err = json!({"error": "unauthorized: valid X-Ctxir-Api-Key or Bearer token required"}).to_string();
                let _ = write_simple_response(
                    &mut client,
                    401,
                    "Unauthorized",
                    "application/json",
                    &auth_hdrs,
                    err.as_bytes(),
                );
                return;
            }
        }
        let body = if clean_path == "/admin/policy" {
            state.admin_policy_json().to_string()
        } else {
            state.admin_tenants_json().to_string()
        };
        let resp_hdrs = cors_headers_for(cors_origin, false);
        let _ = write_simple_response(
            &mut client,
            200,
            "OK",
            "application/json",
            &resp_hdrs,
            body.as_bytes(),
        );
        return;
    }

    if method == "POST" && clean_path == "/admin/policy/reload" {
        if let Some(ref expected_key) = state.config.proxy_api_key {
            if !verify_proxy_auth(expected_key, &headers) {
                if let Ok(mut m) = state.metrics.lock() {
                    m.record_unauthorized();
                }
                let mut auth_hdrs = cors_headers_for(cors_origin, false);
                auth_hdrs.push((
                    "WWW-Authenticate".to_owned(),
                    "Bearer realm=\"ctxir-proxy\"".to_owned(),
                ));
                let err = json!({"error": "unauthorized: valid X-Ctxir-Api-Key or Bearer token required"}).to_string();
                let _ = write_simple_response(
                    &mut client,
                    401,
                    "Unauthorized",
                    "application/json",
                    &auth_hdrs,
                    err.as_bytes(),
                );
                return;
            }
        }
        let resp_hdrs = cors_headers_for(cors_origin, false);
        if state.config.policy_file.is_none() {
            let err = json!({"reloaded": false, "error": "no --policy-file configured"}).to_string();
            let _ = write_simple_response(
                &mut client,
                400,
                "Bad Request",
                "application/json",
                &resp_hdrs,
                err.as_bytes(),
            );
            return;
        }
        match state.reload_policy_from_disk("admin_api") {
            Ok((tenants_count, reload_count)) => {
                let body = json!({
                    "reloaded": true,
                    "tenants_count": tenants_count,
                    "reload_count": reload_count,
                })
                .to_string();
                let _ = write_simple_response(
                    &mut client,
                    200,
                    "OK",
                    "application/json",
                    &resp_hdrs,
                    body.as_bytes(),
                );
            }
            Err(msg) => {
                let body = json!({
                    "reloaded": false,
                    "error": msg,
                })
                .to_string();
                let _ = write_simple_response(
                    &mut client,
                    422,
                    "Unprocessable Entity",
                    "application/json",
                    &resp_hdrs,
                    body.as_bytes(),
                );
            }
        }
        return;
    }

    if method == "GET" && clean_path == "/health" {
        let replicas: Vec<&str> = state.upstreams.iter().map(|u| u.raw_url.as_str()).collect();
        let health_map = state
            .metrics
            .lock()
            .map(|m| m.replica_health_snapshot())
            .unwrap_or_default();
        let body = json!({
            "status": "ok",
            "version": env!("CARGO_PKG_VERSION"),
            "engine": "rust-native",
            "tls_enabled": cfg!(feature = "tls"),
            "custom_ca_loaded": state.custom_ca_loaded,
            "otlp_enabled": state.otlp_enabled,
            "proxy_auth_enabled": state.config.proxy_api_key.is_some(),
            "cors_enabled": cors_origin.is_some(),
            "policy_loaded": state.has_policy(),
            "policy_watch_enabled": state.config.policy_file.is_some() && state.config.policy_watch_interval_ms > 0,
            "state_file_enabled": state.config.state_file.is_some(),
            "audit_log_enabled": state.audit_log.is_some(),
            "webhook_enabled": state.webhook_enabled,
            "pricing_profile": state.pricing_profile,
            "rate_limit_rpm": state.config.rate_limit_rpm,
            "tenant_daily_tokens": state.config.tenant_daily_tokens,
            "tenant_daily_budget_usd": state.config.tenant_daily_budget_usd,
            "upstream": state.config.upstream_base_url,
            "upstreams": replicas,
            "replica_health": health_map,
        })
        .to_string();
        let resp_hdrs = cors_headers_for(cors_origin, false);
        if write_simple_response_with_conn(
            &mut client,
            200,
            "OK",
            "application/json",
            &resp_hdrs,
            body.as_bytes(),
            keep_alive,
        )
        .is_ok()
        {
            *stay_open = keep_alive;
        }
        return;
    }

    if method == "GET" && clean_path == "/metrics" {
        let body = state
            .metrics
            .lock()
            .map(|m| m.snapshot_json().to_string())
            .unwrap_or_else(|_| "{}".to_owned());
        let resp_hdrs = cors_headers_for(cors_origin, false);
        if write_simple_response_with_conn(
            &mut client,
            200,
            "OK",
            "application/json",
            &resp_hdrs,
            body.as_bytes(),
            keep_alive,
        )
        .is_ok()
        {
            *stay_open = keep_alive;
        }
        return;
    }

    if method == "GET" && clean_path == "/metrics/prometheus" {
        let body = state
            .metrics
            .lock()
            .map(|m| m.to_prometheus())
            .unwrap_or_default();
        if write_simple_response_with_conn(
            &mut client,
            200,
            "OK",
            "text/plain; version=0.0.4; charset=utf-8",
            &[],
            body.as_bytes(),
            keep_alive,
        )
        .is_ok()
        {
            *stay_open = keep_alive;
        }
        return;
    }

    // Optional inbound proxy authentication on all forwarded /v1/* (and non-observability) routes.
    if let Some(ref expected_key) = state.config.proxy_api_key {
        if !verify_proxy_auth(expected_key, &headers) {
            if let Ok(mut m) = state.metrics.lock() {
                m.record_unauthorized();
            }
            state.write_audit(
                "unauthorized",
                json!({
                    "method": method,
                    "path": clean_path,
                    "http_status": 401,
                }),
            );
            let mut auth_hdrs = cors_headers_for(cors_origin, false);
            auth_hdrs.push((
                "WWW-Authenticate".to_owned(),
                "Bearer realm=\"ctxir-proxy\"".to_owned(),
            ));
            let err_json = json!({"error": "unauthorized: valid X-Ctxir-Api-Key or Bearer token required"}).to_string();
            let _ = write_simple_response(
                &mut client,
                401,
                "Unauthorized",
                "application/json",
                &auth_hdrs,
                err_json.as_bytes(),
            );
            return;
        }
    }

    struct HealedMeta {
        protocol: &'static str,
        model: String,
        extracted_count: usize,
        sim_hit_ratio: f64,
        stable_prefix_hash: Option<String>,
        input_tokens: usize,
        cached_tokens: usize,
        estimated_cost_usd: f64,
        estimated_savings_usd: f64,
    }

    let mut forward_headers: Vec<(String, String)> = headers
        .into_iter()
        .filter(|(k, _)| !is_hop_by_hop(k))
        .collect();
    let tenant_key = extract_tenant_key(&forward_headers);
    let resolved_policy = state.resolve_policy(&tenant_key);
    let mut outgoing_body = raw_body;
    let mut ctxir_resp_headers: Vec<(String, String)> = cors_headers_for(cors_origin, false);
    let mut is_stream = false;
    let mut healed_meta: Option<HealedMeta> = None;
    let mut affinity_key: Option<String> = None;

    // Optional per-tenant token-bucket rate limiting on LLM API routes (never blocks /health or /metrics).
    if method == "POST" && detect_route_protocol(&path).is_some() && resolved_policy.rpm > 0 {
        let decision = state
            .rate_limiter
            .lock()
            .map(|mut rl| rl.check_with_limits(&tenant_key, resolved_policy.rpm, resolved_policy.burst));
        match decision {
            Ok(Ok(remaining)) => {
                ctxir_resp_headers.push((
                    "X-RateLimit-Limit".to_owned(),
                    resolved_policy.rpm.to_string(),
                ));
                ctxir_resp_headers
                    .push(("X-RateLimit-Remaining".to_owned(), remaining.to_string()));
            }
            Ok(Err(retry_after)) => {
                if let Ok(mut m) = state.metrics.lock() {
                    m.record_rate_limited();
                }
                state.emit_webhook(
                    "rate_limited",
                    json!({
                        "tenant": tenant_key,
                        "path": clean_path,
                        "rpm_limit": resolved_policy.rpm,
                        "retry_after_seconds": retry_after,
                    }),
                );
                state.write_audit(
                    "rate_limited",
                    json!({
                        "tenant": tenant_key,
                        "method": method,
                        "path": clean_path,
                        "http_status": 429,
                        "rpm_limit": resolved_policy.rpm,
                        "retry_after_seconds": retry_after,
                    }),
                );
                let mut rl_headers = cors_headers_for(cors_origin, false);
                rl_headers.push(("Retry-After".to_owned(), retry_after.to_string()));
                rl_headers.push((
                    "X-RateLimit-Limit".to_owned(),
                    resolved_policy.rpm.to_string(),
                ));
                rl_headers.push(("X-RateLimit-Remaining".to_owned(), "0".to_owned()));
                let err_json = json!({
                    "error": "rate limit exceeded",
                    "tenant": tenant_key,
                    "retry_after_seconds": retry_after,
                })
                .to_string();
                let _ = write_simple_response(
                    &mut client,
                    429,
                    "Too Many Requests",
                    "application/json",
                    &rl_headers,
                    err_json.as_bytes(),
                );
                return;
            }
            Err(_) => {}
        }
    }

    if method == "POST" && !outgoing_body.is_empty() && detect_route_protocol(&path).is_some() {
        let parsed: Value = match serde_json::from_slice(&outgoing_body) {
            Ok(v) => v,
            Err(e) => {
                if let Ok(mut m) = state.metrics.lock() {
                    m.record_error();
                }
                let err_json = json!({"error": format!("invalid JSON request body: {e}")}).to_string();
                let _ = write_simple_response(
                    &mut client,
                    400,
                    "Bad Request",
                    "application/json",
                    &[],
                    err_json.as_bytes(),
                );
                return;
            }
        };

        is_stream = parsed
            .get("stream")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let heal_res = {
            let mut sim = match state.simulator.lock() {
                Ok(guard) => guard,
                Err(_) => return,
            };
            if state.config.auto_diff_heal {
                let mut dh = match state.diff_healer.lock() {
                    Ok(guard) => guard,
                    Err(_) => return,
                };
                heal_proxy_payload_with_state(&path, &parsed, &mut sim, &state.config, Some(&mut dh))
            } else {
                heal_proxy_payload_with_state(&path, &parsed, &mut sim, &state.config, None)
            }
        };

        match heal_res {
            Ok(Some(outcome)) => {
                // Optional per-tenant model allowlist enforcement (pre-upstream, returns HTTP 403).
                if !resolved_policy.is_model_allowed(&outcome.model) {
                    if let Ok(mut m) = state.metrics.lock() {
                        m.record_policy_denied();
                    }
                    state.emit_webhook(
                        "policy_denied",
                        json!({
                            "tenant": tenant_key,
                            "path": clean_path,
                            "model": outcome.model,
                            "allowed_models": resolved_policy.allowed_models,
                        }),
                    );
                    state.write_audit(
                        "policy_denied",
                        json!({
                            "tenant": tenant_key,
                            "method": method,
                            "path": clean_path,
                            "model": outcome.model,
                            "http_status": 403,
                        }),
                    );
                    let deny_hdrs = cors_headers_for(cors_origin, false);
                    let err_json = json!({
                        "error": "model not allowed for tenant policy",
                        "tenant": tenant_key,
                        "model": outcome.model,
                        "allowed_models": resolved_policy.allowed_models,
                    })
                    .to_string();
                    let _ = write_simple_response(
                        &mut client,
                        403,
                        "Forbidden",
                        "application/json",
                        &deny_hdrs,
                        err_json.as_bytes(),
                    );
                    return;
                }

                // Apply optional per-model custom pricing override from `--policy-file` (hot-reloadable!).
                let (eff_cost_usd, eff_savings_usd) = state.resolve_model_cost(
                    &outcome.model,
                    outcome.cached_tokens,
                    outcome.prefill_tokens,
                    outcome.estimated_cost_usd,
                    outcome.estimated_savings_usd,
                );

                // Atomic pre-upstream per-tenant rolling UTC-day token quota, USD budget cap, and cost/savings attribution.
                let usage_res = state.daily_quota.lock().map(|mut q| {
                    q.try_consume_usage(
                        &tenant_key,
                        outcome.input_tokens as u64,
                        resolved_policy.daily_tokens,
                        eff_cost_usd,
                        eff_savings_usd,
                        resolved_policy.daily_budget_usd,
                    )
                });
                match usage_res {
                    Ok(Ok(cons)) => {
                        if let Ok(mut m) = state.metrics.lock() {
                            if cons.rolled {
                                m.reset_tenant_tokens_today();
                            }
                            if resolved_policy.daily_tokens > 0 {
                                m.set_tenant_tokens_today(&tenant_key, cons.tokens_used);
                            }
                            m.set_tenant_cost_today(
                                &tenant_key,
                                cons.cost_used_usd,
                                cons.savings_used_usd,
                            );
                        }
                        if resolved_policy.daily_tokens > 0 {
                            ctxir_resp_headers.push((
                                "X-Ctxir-Tenant-Tokens-Used".to_owned(),
                                cons.tokens_used.to_string(),
                            ));
                            ctxir_resp_headers.push((
                                "X-Ctxir-Tenant-Tokens-Remaining".to_owned(),
                                cons.tokens_remaining.to_string(),
                            ));
                            ctxir_resp_headers.push((
                                "X-Ctxir-Tenant-Tokens-Limit".to_owned(),
                                resolved_policy.daily_tokens.to_string(),
                            ));
                        }
                        if resolved_policy.daily_budget_usd > 0.0 {
                            ctxir_resp_headers.push((
                                "X-Ctxir-Tenant-Budget-Used-Usd".to_owned(),
                                format!("{:.6}", cons.cost_used_usd),
                            ));
                            ctxir_resp_headers.push((
                                "X-Ctxir-Tenant-Budget-Remaining-Usd".to_owned(),
                                format!("{:.6}", cons.budget_remaining_usd),
                            ));
                            ctxir_resp_headers.push((
                                "X-Ctxir-Tenant-Budget-Limit-Usd".to_owned(),
                                format!("{:.6}", resolved_policy.daily_budget_usd),
                            ));
                        }
                    }
                    Ok(Err(QuotaRejection::TokenQuota { used, retry_after })) => {
                        if let Ok(mut m) = state.metrics.lock() {
                            m.record_quota_exceeded();
                        }
                        state.emit_webhook(
                            "quota_exceeded",
                            json!({
                                "tenant": tenant_key,
                                "path": clean_path,
                                "model": outcome.model,
                                "tokens_used": used,
                                "tokens_requested": outcome.input_tokens,
                                "tokens_limit": resolved_policy.daily_tokens,
                                "retry_after_seconds": retry_after,
                            }),
                        );
                        state.write_audit(
                            "quota_exceeded",
                            json!({
                                "tenant": tenant_key,
                                "method": method,
                                "path": clean_path,
                                "model": outcome.model,
                                "http_status": 429,
                                "tokens_used": used,
                                "tokens_requested": outcome.input_tokens,
                                "tokens_limit": resolved_policy.daily_tokens,
                            }),
                        );
                        let mut q_hdrs = cors_headers_for(cors_origin, false);
                        q_hdrs.push(("Retry-After".to_owned(), retry_after.to_string()));
                        q_hdrs.push(("X-Ctxir-Tenant-Tokens-Used".to_owned(), used.to_string()));
                        q_hdrs.push((
                            "X-Ctxir-Tenant-Tokens-Remaining".to_owned(),
                            "0".to_owned(),
                        ));
                        q_hdrs.push((
                            "X-Ctxir-Tenant-Tokens-Limit".to_owned(),
                            resolved_policy.daily_tokens.to_string(),
                        ));
                        let err_json = json!({
                            "error": "tenant daily token quota exceeded",
                            "tenant": tenant_key,
                            "tokens_used": used,
                            "tokens_requested": outcome.input_tokens,
                            "tokens_limit": resolved_policy.daily_tokens,
                            "retry_after_seconds": retry_after,
                        })
                        .to_string();
                        let _ = write_simple_response(
                            &mut client,
                            429,
                            "Too Many Requests",
                            "application/json",
                            &q_hdrs,
                            err_json.as_bytes(),
                        );
                        return;
                    }
                    Ok(Err(QuotaRejection::BudgetCap {
                        spent_usd,
                        retry_after,
                    })) => {
                        if let Ok(mut m) = state.metrics.lock() {
                            m.record_budget_exceeded();
                        }
                        state.emit_webhook(
                            "budget_exceeded",
                            json!({
                                "tenant": tenant_key,
                                "path": clean_path,
                                "model": outcome.model,
                                "cost_used_usd": spent_usd,
                                "cost_requested_usd": round_usd(eff_cost_usd),
                                "budget_limit_usd": resolved_policy.daily_budget_usd,
                                "retry_after_seconds": retry_after,
                            }),
                        );
                        state.write_audit(
                            "budget_exceeded",
                            json!({
                                "tenant": tenant_key,
                                "method": method,
                                "path": clean_path,
                                "model": outcome.model,
                                "http_status": 429,
                                "cost_used_usd": spent_usd,
                                "cost_requested_usd": round_usd(eff_cost_usd),
                                "budget_limit_usd": resolved_policy.daily_budget_usd,
                            }),
                        );
                        let mut b_hdrs = cors_headers_for(cors_origin, false);
                        b_hdrs.push(("Retry-After".to_owned(), retry_after.to_string()));
                        b_hdrs.push((
                            "X-Ctxir-Tenant-Budget-Used-Usd".to_owned(),
                            format!("{spent_usd:.6}"),
                        ));
                        b_hdrs.push((
                            "X-Ctxir-Tenant-Budget-Remaining-Usd".to_owned(),
                            format!("{:.6}", (resolved_policy.daily_budget_usd - spent_usd).max(0.0)),
                        ));
                        b_hdrs.push((
                            "X-Ctxir-Tenant-Budget-Limit-Usd".to_owned(),
                            format!("{:.6}", resolved_policy.daily_budget_usd),
                        ));
                        let err_json = json!({
                            "error": "tenant daily USD budget exceeded",
                            "tenant": tenant_key,
                            "cost_used_usd": spent_usd,
                            "cost_requested_usd": round_usd(eff_cost_usd),
                            "budget_limit_usd": resolved_policy.daily_budget_usd,
                            "retry_after_seconds": retry_after,
                        })
                        .to_string();
                        let _ = write_simple_response(
                            &mut client,
                            429,
                            "Too Many Requests",
                            "application/json",
                            &b_hdrs,
                            err_json.as_bytes(),
                        );
                        return;
                    }
                    Err(_) => {}
                }
                ctxir_resp_headers.push((
                    "X-Ctxir-Est-Cost-Usd".to_owned(),
                    format!("{eff_cost_usd:.6}"),
                ));
                ctxir_resp_headers.push((
                    "X-Ctxir-Est-Savings-Usd".to_owned(),
                    format!("{eff_savings_usd:.6}"),
                ));
                outgoing_body = serde_json::to_vec(&outcome.body).unwrap_or_default();
                if !forward_headers
                    .iter()
                    .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                {
                    forward_headers.push(("Content-Type".to_owned(), "application/json".to_owned()));
                }
                for (hk, hv) in outcome.extra_upstream_headers {
                    if !forward_headers
                        .iter()
                        .any(|(existing, _)| existing.eq_ignore_ascii_case(&hk))
                    {
                        forward_headers.push((hk, hv));
                    }
                }
                if let Some(ref ak) = outcome.affinity_key {
                    forward_headers.push(("X-Ctxir-Affinity-Key".to_owned(), ak.clone()));
                    ctxir_resp_headers.push(("X-Ctxir-Affinity-Key".to_owned(), ak.clone()));
                }
                if let Some(ref sp) = outcome.stable_prefix_hash {
                    forward_headers.push(("X-Ctxir-Stable-Prefix-Hash".to_owned(), sp.clone()));
                    ctxir_resp_headers.push(("X-Ctxir-Stable-Prefix-Hash".to_owned(), sp.clone()));
                }
                ctxir_resp_headers.push((
                    "X-Ctxir-Auto-Healed".to_owned(),
                    if outcome.extracted_volatile_count > 0 {
                        "true".to_owned()
                    } else {
                        "false".to_owned()
                    },
                ));
                ctxir_resp_headers.push((
                    "X-Ctxir-Extracted-Count".to_owned(),
                    outcome.extracted_volatile_count.to_string(),
                ));
                if outcome.diff_healed_count > 0 {
                    ctxir_resp_headers.push((
                        "X-Ctxir-Diff-Healed-Lines".to_owned(),
                        outcome.diff_healed_count.to_string(),
                    ));
                    if let Ok(mut m) = state.metrics.lock() {
                        m.record_diff_heal(outcome.diff_healed_count);
                    }
                }
                if outcome.compacted_tools_count > 0 {
                    ctxir_resp_headers.push((
                        "X-Ctxir-Compacted-Tools".to_owned(),
                        outcome.compacted_tools_count.to_string(),
                    ));
                    if let Ok(mut m) = state.metrics.lock() {
                        m.record_compaction(
                            outcome.compacted_tools_count,
                            outcome.compacted_chars_saved,
                        );
                    }
                }
                ctxir_resp_headers.push((
                    "X-Ctxir-Sim-Cache-Hit".to_owned(),
                    format!("{:.4}", outcome.simulated_cache_hit_ratio),
                ));
                affinity_key = outcome.affinity_key;
                healed_meta = Some(HealedMeta {
                    protocol: outcome.protocol,
                    model: outcome.model,
                    extracted_count: outcome.extracted_volatile_count,
                    sim_hit_ratio: outcome.simulated_cache_hit_ratio,
                    stable_prefix_hash: outcome.stable_prefix_hash,
                    input_tokens: outcome.input_tokens,
                    cached_tokens: outcome.cached_tokens,
                    estimated_cost_usd: eff_cost_usd,
                    estimated_savings_usd: eff_savings_usd,
                });
            }
            Ok(None) => {
                if let Ok(mut m) = state.metrics.lock() {
                    m.record_passthrough();
                }
            }
            Err(msg) => {
                if let Ok(mut m) = state.metrics.lock() {
                    m.record_error();
                }
                let err_json = json!({"error": msg}).to_string();
                let _ = write_simple_response(
                    &mut client,
                    422,
                    "Unprocessable Entity",
                    "application/json",
                    &[],
                    err_json.as_bytes(),
                );
                return;
            }
        }
    } else if let Ok(mut m) = state.metrics.lock() {
        m.record_passthrough();
    }

    let _prefix_queue_guard = if state.config.prefix_affinity_queue
        && method == "POST"
        && detect_route_protocol(&path).is_some()
    {
        let q_key = affinity_key.as_deref().unwrap_or(clean_path);
        let (guard, reordered) = state.prefix_scheduler.acquire(q_key);
        if reordered {
            if let Ok(mut m) = state.metrics.lock() {
                m.record_queue_reordered();
            }
            ctxir_resp_headers.push(("X-Ctxir-Queue-Reordered".to_owned(), "true".to_owned()));
        }
        Some(guard)
    } else {
        None
    };

    // Rank upstream replicas via BLAKE3 Rendezvous Hashing (HRW), placing proactively-healthy
    // replicas first and demoting known-unhealthy replicas to last-resort failover.
    let mut candidate_order: Vec<&ParsedUpstream> = if state.upstreams.len() > 1 {
        let key = affinity_key.as_deref().unwrap_or(clean_path);
        let urls: Vec<String> = state.upstreams.iter().map(|u| u.raw_url.clone()).collect();
        let ranked = rank_replicas_hrw(key, &urls);
        let health_snap = state
            .metrics
            .lock()
            .map(|m| m.replica_health_snapshot())
            .unwrap_or_default();
        let mut healthy = Vec::new();
        let mut unhealthy = Vec::new();
        for url in &ranked {
            if let Some(parsed) = state.upstreams.iter().find(|p| p.raw_url == *url) {
                if health_snap.get(url).copied().unwrap_or(true) {
                    healthy.push(parsed);
                } else {
                    unhealthy.push(parsed);
                }
            }
        }
        healthy.extend(unhealthy);
        healthy
    } else {
        state.upstreams.iter().collect()
    };

    let spillover_overflow = state.fallback_upstream.is_some()
        && state.config.spillover_above_tokens > 0
        && healed_meta
            .as_ref()
            .is_some_and(|h| h.input_tokens > state.config.spillover_above_tokens);
    let primary_count = if spillover_overflow {
        candidate_order.clear();
        if let Some(ref fb) = state.fallback_upstream {
            candidate_order.push(fb);
        }
        0usize
    } else {
        let pc = candidate_order.len();
        if let Some(ref fb) = state.fallback_upstream {
            candidate_order.push(fb);
        }
        pc
    };

    let apply_fallback_model = |raw: &[u8]| -> Vec<u8> {
        let Some(ref fb_model) = state.config.fallback_model else {
            return raw.to_vec();
        };
        if raw.is_empty() {
            return Vec::new();
        }
        if let Ok(mut val) = serde_json::from_slice::<Value>(raw) {
            if let Some(obj) = val.as_object_mut() {
                obj.insert("model".to_owned(), Value::String(fb_model.clone()));
                if let Ok(bytes) = serde_json::to_vec(&val) {
                    return bytes;
                }
            }
        }
        raw.to_vec()
    };

    struct DispatchedUpstream<'a> {
        reader: BufReader<UpstreamStream>,
        status_line: String,
        replica: &'a ParsedUpstream,
        ttft_ms: f64,
        is_fallback: bool,
        attempt: usize,
    }
    let mut dispatched: Option<DispatchedUpstream<'_>> = None;
    let mut last_err = String::new();
    for (attempt, replica) in candidate_order.iter().enumerate() {
        let is_fallback = state.fallback_upstream.is_some() && attempt >= primary_count;
        let mut upstream = match connect_upstream(
            replica,
            None,
            timeout,
            #[cfg(feature = "tls")]
            &state.tls_config,
        ) {
            Ok(s) => s,
            Err(e) => {
                last_err = format!("{} ({e})", replica.raw_url);
                continue;
            }
        };
        let dispatch_body = if is_fallback {
            apply_fallback_model(&outgoing_body)
        } else {
            outgoing_body.clone()
        };
        let upstream_path = join_upstream_path(&replica.base_path, &path);
        let mut req_head = format!(
            "{method} {upstream_path} HTTP/1.1\r\nHost: {}\r\nAccept-Encoding: identity\r\nConnection: close\r\n",
            replica.host_header
        );
        if !dispatch_body.is_empty() || matches!(method.as_str(), "POST" | "PUT" | "PATCH") {
            req_head.push_str(&format!("Content-Length: {}\r\n", dispatch_body.len()));
        }
        for (k, v) in &forward_headers {
            req_head.push_str(&format!("{k}: {v}\r\n"));
        }
        req_head.push_str("\r\n");

        let up_send_t0 = Instant::now();
        if upstream.write_all(req_head.as_bytes()).is_err()
            || (!dispatch_body.is_empty() && upstream.write_all(&dispatch_body).is_err())
            || upstream.flush().is_err()
        {
            last_err = format!("{} (upstream write failed)", replica.raw_url);
            continue;
        }
        let mut reader = BufReader::new(upstream);
        let mut status_line = String::new();
        if reader.read_line(&mut status_line).unwrap_or(0) == 0 {
            last_err = format!("{} (empty upstream response)", replica.raw_url);
            continue;
        }
        let ttft_ms = up_send_t0.elapsed().as_secs_f64() * 1000.0;
        let sc = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(200);
        if matches!(sc, 502..=504) && attempt + 1 < candidate_order.len() {
            last_err = format!("{} (HTTP {sc})", replica.raw_url);
            continue;
        }
        dispatched = Some(DispatchedUpstream {
            reader,
            status_line,
            replica,
            ttft_ms,
            is_fallback,
            attempt,
        });
        break;
    }

    let DispatchedUpstream {
        reader: mut up_reader,
        status_line,
        replica: chosen_replica,
        ttft_ms,
        is_fallback,
        attempt: chosen_attempt,
    } = match dispatched {
        Some(d) => d,
        None => {
            if let Ok(mut m) = state.metrics.lock() {
                m.record_error();
            }
            let err_json = json!({"error": format!("upstream error: {last_err}")}).to_string();
            let _ = write_simple_response(
                &mut client,
                502,
                "Bad Gateway",
                "application/json",
                &[],
                err_json.as_bytes(),
            );
            return;
        }
    };

    if is_fallback {
        let reason = if spillover_overflow {
            "context_overflow"
        } else {
            "upstream_error"
        };
        if let Ok(mut m) = state.metrics.lock() {
            m.record_spillover();
        }
        ctxir_resp_headers.push(("X-Ctxir-Spillover".to_owned(), reason.to_owned()));
    } else if chosen_attempt > 0 {
        if let Ok(mut m) = state.metrics.lock() {
            m.record_failover();
        }
        state.emit_webhook(
            "replica_failover",
            json!({
                "tenant": tenant_key,
                "path": clean_path,
                "selected_replica": chosen_replica.raw_url,
                "failed_attempt_count": chosen_attempt,
                "last_error": last_err,
            }),
        );
    }

    ctxir_resp_headers.push((
        "X-Ctxir-Target-Replica".to_owned(),
        chosen_replica.raw_url.clone(),
    ));
    if let Some(ref hm) = healed_meta {
        if let Ok(mut m) = state.metrics.lock() {
            m.record_healed(
                hm.protocol,
                &path,
                &chosen_replica.raw_url,
                hm.extracted_count,
                hm.sim_hit_ratio,
                hm.stable_prefix_hash.clone(),
            );
        }
    }
    if let Ok(mut m) = state.metrics.lock() {
        m.record_ttft(ttft_ms);
    }

    let mut up_headers: Vec<(String, String)> = Vec::new();
    let mut resp_is_sse = is_stream;
    let mut resp_is_chunked = false;
    loop {
        let mut line = String::new();
        if up_reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("content-type") {
                let ct_low = val.to_ascii_lowercase();
                if ct_low.contains("text/event-stream")
                    || ct_low.contains("application/x-ndjson")
                    || ct_low.contains("application/ndjson")
                {
                    resp_is_sse = true;
                }
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                resp_is_chunked = true;
            }
            if !is_hop_by_hop(&key) {
                up_headers.push((key, val));
            }
        }
    }

    let mut real_usage: Option<(u64, u64, bool)> = None;

    if resp_is_sse {
        let mut resp_head = format!("{}\r\n", status_line.trim_end_matches(&['\r', '\n'][..]));
        for (k, v) in &up_headers {
            resp_head.push_str(&format!("{k}: {v}\r\n"));
        }
        for (k, v) in &ctxir_resp_headers {
            resp_head.push_str(&format!("{k}: {v}\r\n"));
        }
        resp_head.push_str("Connection: close\r\n\r\n");
        if client.write_all(resp_head.as_bytes()).is_err() {
            return;
        }
        if resp_is_chunked {
            let _ = stream_chunked_sse(&mut up_reader, &mut client, &mut real_usage);
        } else {
            let mut line_buf = Vec::new();
            loop {
                line_buf.clear();
                match up_reader.read_until(b'\n', &mut line_buf) {
                    Ok(0) => break,
                    Ok(_) => {
                        inspect_stream_line_usage(&line_buf, &mut real_usage);
                        if client.write_all(&line_buf).is_err() || client.flush().is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        }
    } else {
        let resp_body = if resp_is_chunked {
            read_chunked_body_to_vec(&mut up_reader).unwrap_or_default()
        } else {
            let mut buf = Vec::new();
            let _ = up_reader.read_to_end(&mut buf);
            buf
        };
        if resp_body.first() == Some(&b'{') {
            if let Ok(val) = serde_json::from_slice::<Value>(&resp_body) {
                real_usage = extract_upstream_usage_from_value(&val);
                if let Some((pt, ct, has_cache)) = real_usage {
                    ctxir_resp_headers
                        .push(("X-Ctxir-Upstream-Prompt-Tokens".to_owned(), pt.to_string()));
                    if has_cache {
                        ctxir_resp_headers
                            .push(("X-Ctxir-Upstream-Cached-Tokens".to_owned(), ct.to_string()));
                    }
                }
            }
        }
        let mut resp_head = format!("{}\r\n", status_line.trim_end_matches(&['\r', '\n'][..]));
        for (k, v) in &up_headers {
            resp_head.push_str(&format!("{k}: {v}\r\n"));
        }
        for (k, v) in &ctxir_resp_headers {
            resp_head.push_str(&format!("{k}: {v}\r\n"));
        }
        let conn_line = if keep_alive {
            "Connection: keep-alive\r\nKeep-Alive: timeout=5, max=128\r\n"
        } else {
            "Connection: close\r\n"
        };
        resp_head.push_str(&format!(
            "Content-Length: {}\r\n{conn_line}\r\n",
            resp_body.len()
        ));
        if client.write_all(resp_head.as_bytes()).is_ok()
            && client.write_all(&resp_body).is_ok()
            && client.flush().is_ok()
        {
            *stay_open = keep_alive;
        }
    }

    let mut real_cost_opt: Option<f64> = None;
    let mut real_sav_opt: Option<f64> = None;
    if let Some((pt, ct, has_cache)) = real_usage {
        let prefill = pt.saturating_sub(ct) as usize;
        let cached = ct as usize;
        let (_, pm) = resolve_pricing_profile(state.pricing_profile)
            .unwrap_or(("vllm", PricingModel::vllm_cluster()));
        let base_cost = (prefill as f64 * pm.input_per_million_usd
            + cached as f64 * pm.cached_input_per_million_usd)
            / 1_000_000.0;
        let base_sav = (cached as f64
            * (pm.input_per_million_usd - pm.cached_input_per_million_usd).max(0.0))
            / 1_000_000.0;
        let model_name = healed_meta
            .as_ref()
            .map(|h| h.model.as_str())
            .unwrap_or("default");
        let (real_cost, real_sav) =
            state.resolve_model_cost(model_name, cached, prefill, base_cost, base_sav);
        real_cost_opt = Some(round_usd(real_cost));
        real_sav_opt = Some(round_usd(real_sav));
        if let Ok(mut m) = state.metrics.lock() {
            m.record_upstream_usage(pt, ct, has_cache, real_cost, real_sav);
        }
    }

    let http_status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(200);

    if state.config.debug_requests {
        let elapsed_ms = unix_time_nanos().saturating_sub(req_start_ns) / 1_000_000;
        let (proto_lbl, model_lbl, healed_lbl, vol_cnt) = match healed_meta.as_ref() {
            Some(hm) => (
                hm.protocol,
                hm.model.as_str(),
                if hm.extracted_count > 0 { "true" } else { "false" },
                hm.extracted_count,
            ),
            None => ("passthrough", "-", "false", 0),
        };
        eprintln!(
            "[ctxir-debug] {method} {clean_path} proto={proto_lbl} status={http_status} model={model_lbl} healed={healed_lbl} volatile={vol_cnt} stream={} ms={elapsed_ms}",
            if resp_is_sse { "true" } else { "false" }
        );
    }

    if let Some(hm) = healed_meta {
        state.write_audit(
            "allowed",
            json!({
                "tenant": tenant_key,
                "method": method,
                "path": clean_path,
                "protocol": hm.protocol,
                "model": hm.model,
                "http_status": http_status,
                "input_tokens": hm.input_tokens,
                "cached_tokens": hm.cached_tokens,
                "estimated_cost_usd": round_usd(hm.estimated_cost_usd),
                "estimated_savings_usd": round_usd(hm.estimated_savings_usd),
                "auto_healed": hm.extracted_count > 0,
                "target_replica": chosen_replica.raw_url,
            }),
        );
        if let Some(ref tx) = state.otlp_tx {
            let span_id_num = state.next_span_id.fetch_add(1, Ordering::Relaxed);
            let _ = tx.try_send(Some(OtlpSpanRecord {
                span_id_num,
                start_ns: req_start_ns,
                end_ns: unix_time_nanos(),
                tenant: tenant_key,
                protocol: hm.protocol,
                model: hm.model,
                route: clean_path.to_owned(),
                replica: chosen_replica.raw_url.clone(),
                auto_healed: hm.extracted_count > 0,
                extracted_count: hm.extracted_count,
                input_tokens: hm.input_tokens,
                sim_cache_hit_ratio: hm.sim_hit_ratio,
                est_cost_usd: round_usd(hm.estimated_cost_usd),
                est_savings_usd: round_usd(hm.estimated_savings_usd),
                upstream_prompt_tokens: real_usage.map(|(pt, _, _)| pt),
                upstream_cached_tokens: real_usage.and_then(|(_, ct, hc)| if hc { Some(ct) } else { None }),
                real_upstream_cost_usd: real_cost_opt,
                real_upstream_savings_usd: real_sav_opt,
                stable_prefix_hash: hm.stable_prefix_hash,
                affinity_key,
                http_status,
            }));
        }
    }
}

pub struct ProxyServer {
    addr: SocketAddr,
    stop_flag: Arc<AtomicBool>,
    state: Arc<SharedState>,
    handle: Option<thread::JoinHandle<()>>,
    probe_handle: Option<thread::JoinHandle<()>>,
    policy_watch_handle: Option<thread::JoinHandle<()>>,
    otlp_stop_tx: Option<SyncSender<Option<OtlpSpanRecord>>>,
    otlp_handle: Option<thread::JoinHandle<()>>,
    webhook_stop_tx: Option<SyncSender<Option<WebhookEventRecord>>>,
    webhook_handle: Option<thread::JoinHandle<()>>,
}

impl ProxyServer {
    pub fn start(config: ProxyConfig) -> Result<Self, String> {
        #[cfg(not(feature = "tls"))]
        if config.ca_cert_path.is_some() {
            return Err(
                "ca_cert_path requires the `tls` feature; rebuild ctxir-proxy with default features"
                    .to_owned(),
            );
        }
        let custom_ca_loaded = config.ca_cert_path.is_some();
        #[cfg(feature = "tls")]
        let tls_config = build_tls_config(config.ca_cert_path.as_deref())?;
        Self::start_inner(
            config,
            custom_ca_loaded,
            #[cfg(feature = "tls")]
            tls_config,
        )
    }

    #[cfg(feature = "tls")]
    pub fn start_with_tls_config(
        config: ProxyConfig,
        tls_config: Arc<ClientConfig>,
    ) -> Result<Self, String> {
        let custom_ca_loaded = config.ca_cert_path.is_some();
        Self::start_inner(config, custom_ca_loaded, tls_config)
    }

    fn start_inner(
        config: ProxyConfig,
        custom_ca_loaded: bool,
        #[cfg(feature = "tls")] tls_config: Arc<ClientConfig>,
    ) -> Result<Self, String> {
        let raw_upstreams = config.effective_upstreams();
        let mut upstreams = Vec::with_capacity(raw_upstreams.len());
        for raw in &raw_upstreams {
            upstreams.push(parse_upstream_url(raw)?);
        }
        let bind_addr = format!("{}:{}", config.host, config.port);
        let listener = TcpListener::bind(&bind_addr)
            .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to configure listener: {e}"))?;

        let otlp_parsed = match config.otlp_endpoint.as_deref() {
            Some(ep) if !ep.trim().is_empty() => {
                let parsed = parse_upstream_url(ep)?;
                let path = if parsed.base_path.is_empty() || parsed.base_path == "/" {
                    "/v1/traces".to_owned()
                } else {
                    parsed.base_path.clone()
                };
                Some((
                    parsed,
                    path,
                    config.otlp_service_name.clone(),
                    config.otlp_headers.clone(),
                ))
            }
            _ => None,
        };
        let otlp_enabled = otlp_parsed.is_some();
        let initial_policy_bytes = match config.policy_file.as_deref() {
            Some(path) if !path.trim().is_empty() => std::fs::read(path).ok(),
            _ => None,
        };
        let policy = match config.policy_file.as_deref() {
            Some(path) if !path.trim().is_empty() => Some(PolicyConfig::from_json_file(path)?),
            _ => None,
        };
        let webhook_parsed = match config.webhook_url.as_deref() {
            Some(ep) if !ep.trim().is_empty() => {
                let parsed = parse_upstream_url(ep)?;
                let path = if parsed.base_path.is_empty() {
                    "/".to_owned()
                } else {
                    parsed.base_path.clone()
                };
                Some((parsed, path, config.webhook_secret.clone()))
            }
            _ => None,
        };
        let webhook_enabled = webhook_parsed.is_some();
        let (webhook_tx, webhook_rx) = if webhook_enabled {
            let (tx, rx) = mpsc::sync_channel::<Option<WebhookEventRecord>>(1024);
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let webhook_stop_tx = webhook_tx.clone();

        let (otlp_tx, otlp_rx) = if otlp_enabled {
            let (tx, rx) = mpsc::sync_channel::<Option<OtlpSpanRecord>>(1024);
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let otlp_stop_tx = otlp_tx.clone();
        let rate_limiter = Mutex::new(TenantRateLimiter::new());
        let quota_tracker = TenantDailyTokenQuota::new(config.state_file.clone())?;
        let restored = quota_tracker.full_snapshot();
        let daily_quota = Mutex::new(quota_tracker);

        let (pricing_profile, pricing_model) = resolve_pricing_profile(&config.pricing_profile)?;
        let simulator = PrefixCacheSimulator::new(config.kv_capacity_tokens, pricing_model);
        let mut metrics = ProxyMetrics::default();
        let canonical_urls: Vec<String> = upstreams.iter().map(|u| u.raw_url.clone()).collect();
        metrics.init_replicas(&canonical_urls);
        for (tenant, used) in restored.usage {
            metrics.set_tenant_tokens_today(&tenant, used);
        }
        for (tenant, cost) in restored.cost_usd {
            let saved = restored.savings_usd.get(&tenant).copied().unwrap_or(0.0);
            metrics.set_tenant_cost_today(&tenant, cost, saved);
        }
        let probe_interval_ms = config.health_check_interval_ms;
        let policy_watch_interval_ms = config.policy_watch_interval_ms;
        let policy_watch_path = config.policy_file.clone();
        let audit_log = match config.audit_log_path.as_deref() {
            Some(path) if !path.trim().is_empty() => {
                let p = Path::new(path);
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| format!("failed to create audit log directory: {e}"))?;
                    }
                }
                let file = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                    .map_err(|e| format!("failed to open audit log `{path}`: {e}"))?;
                Some(Mutex::new(BufWriter::new(file)))
            }
            _ => None,
        };
        let fallback_upstream = match config.fallback_upstream.as_deref() {
            Some(fb) if !fb.trim().is_empty() => Some(parse_upstream_url(fb)?),
            _ => None,
        };
        let state = Arc::new(SharedState {
            config,
            pricing_profile,
            upstreams,
            custom_ca_loaded,
            otlp_enabled,
            otlp_tx,
            webhook_enabled,
            webhook_tx,
            audit_log,
            next_span_id: AtomicU64::new(1),
            policy: RwLock::new(policy),
            rate_limiter,
            daily_quota,
            #[cfg(feature = "tls")]
            tls_config,
            simulator: Mutex::new(simulator),
            diff_healer: Mutex::new(PrefixDiffHealer::default()),
            prefix_scheduler: PrefixAffinityScheduler::new(4),
            fallback_upstream,
            metrics: Mutex::new(metrics),
        });
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);

        let webhook_handle = match (webhook_parsed, webhook_rx) {
            (Some((target, webhook_path, webhook_secret)), Some(rx)) => {
                let wh_state = Arc::clone(&state);
                Some(thread::spawn(move || {
                    while let Ok(Some(rec)) = rx.recv() {
                        let bytes = serde_json::to_vec(&rec.payload).unwrap_or_default();
                        let ok = deliver_webhook_once(
                            &target,
                            &webhook_path,
                            webhook_secret.as_deref(),
                            rec.event_type,
                            &bytes,
                            #[cfg(feature = "tls")]
                            &wh_state.tls_config,
                        );
                        if let Ok(mut m) = wh_state.metrics.lock() {
                            if ok {
                                m.record_webhook_delivered();
                            } else {
                                m.record_webhook_error();
                            }
                        }
                    }
                }))
            }
            _ => None,
        };

        let otlp_handle = match (otlp_parsed, otlp_rx) {
            (Some((target, otlp_path, service_name, otlp_headers)), Some(rx)) => {
                let otlp_state = Arc::clone(&state);
                Some(thread::spawn(move || {
                    while let Ok(Some(rec)) = rx.recv() {
                        let payload = build_otlp_span_payload(&service_name, &rec);
                        let bytes = serde_json::to_vec(&payload).unwrap_or_default();
                        let ok = export_otlp_span_once(
                            &target,
                            &otlp_path,
                            &otlp_headers,
                            &bytes,
                            #[cfg(feature = "tls")]
                            &otlp_state.tls_config,
                        );
                        if let Ok(mut m) = otlp_state.metrics.lock() {
                            if ok {
                                m.record_otlp_exported();
                            } else {
                                m.record_otlp_error();
                            }
                        }
                    }
                }))
            }
            _ => None,
        };

        let probe_handle = if probe_interval_ms > 0 {
            let probe_state = Arc::clone(&state);
            let probe_stop = Arc::clone(&stop_flag);
            Some(thread::spawn(move || {
                while !probe_stop.load(Ordering::Relaxed) {
                    for replica in &probe_state.upstreams {
                        let ok = probe_upstream_once(
                            replica,
                            &probe_state.config.health_check_path,
                            #[cfg(feature = "tls")]
                            &probe_state.tls_config,
                        );
                        if let Ok(mut m) = probe_state.metrics.lock() {
                            m.set_replica_health(&replica.raw_url, ok);
                        }
                    }
                    let mut slept = 0u64;
                    while slept < probe_interval_ms && !probe_stop.load(Ordering::Relaxed) {
                        let step = (probe_interval_ms - slept).min(25);
                        thread::sleep(Duration::from_millis(step));
                        slept += step;
                    }
                }
            }))
        } else {
            None
        };

        let policy_watch_handle = if policy_watch_interval_ms > 0 {
            if let Some(watch_path) = policy_watch_path {
                let watch_state = Arc::clone(&state);
                let watch_stop = Arc::clone(&stop_flag);
                let mut last_bytes = initial_policy_bytes.unwrap_or_default();
                Some(thread::spawn(move || {
                    while !watch_stop.load(Ordering::Relaxed) {
                        let mut slept = 0u64;
                        while slept < policy_watch_interval_ms
                            && !watch_stop.load(Ordering::Relaxed)
                        {
                            let step = (policy_watch_interval_ms - slept).min(25);
                            thread::sleep(Duration::from_millis(step));
                            slept += step;
                        }
                        if watch_stop.load(Ordering::Relaxed) {
                            break;
                        }
                        if let Ok(cur_bytes) = std::fs::read(&watch_path) {
                            if cur_bytes != last_bytes {
                                last_bytes = cur_bytes;
                                let _ = watch_state.reload_policy_from_disk("file_watch");
                            }
                        }
                    }
                }))
            } else {
                None
            }
        } else {
            None
        };

        let server_state = Arc::clone(&state);
        let handle = thread::spawn(move || {
            while !stop_clone.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let st = Arc::clone(&state);
                        thread::spawn(move || handle_connection(stream, st));
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            addr,
            stop_flag,
            state: server_state,
            handle: Some(handle),
            probe_handle,
            policy_watch_handle,
            otlp_stop_tx,
            otlp_handle,
            webhook_stop_tx,
            webhook_handle,
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    pub fn shutdown(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if let Some(ph) = self.probe_handle.take() {
            let _ = ph.join();
        }
        if let Some(pwh) = self.policy_watch_handle.take() {
            let _ = pwh.join();
        }
        if let Ok(q) = self.state.daily_quota.lock() {
            q.persist();
        }
        if let Some(tx) = self.otlp_stop_tx.take() {
            let _ = tx.send(None);
        }
        if let Some(oh) = self.otlp_handle.take() {
            let _ = oh.join();
        }
        if let Some(tx) = self.webhook_stop_tx.take() {
            let _ = tx.send(None);
        }
        if let Some(wh) = self.webhook_handle.take() {
            let _ = wh.join();
        }
    }
}

impl Drop for ProxyServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn http_request(addr: SocketAddr, raw: &str) -> String {
        let mut stream = TcpStream::connect(addr).unwrap();
        stream.write_all(raw.as_bytes()).unwrap();
        stream.flush().unwrap();
        let _ = stream.shutdown(std::net::Shutdown::Write);
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        resp
    }

    fn start_stub_upstream() -> (SocketAddr, Arc<Mutex<Vec<Value>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = Arc::clone(&seen);

        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                if let Ok(Some(ParsedHttpRequest { body, .. })) =
                    read_http_request(&stream, 1024 * 1024)
                {
                    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    let is_stream = parsed
                        .get("stream")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    seen_clone.lock().unwrap().push(parsed);
                    if is_stream {
                        let sse = concat!(
                            "HTTP/1.1 200 OK\r\n",
                            "Content-Type: text/event-stream\r\n",
                            "Connection: close\r\n\r\n",
                            "data: {\"delta\":\"hi\"}\n\n",
                            "data: [DONE]\n\n"
                        );
                        let _ = stream.write_all(sse.as_bytes());
                    } else {
                        let out = json!({"ok": true}).to_string();
                        let _ = write_simple_response(
                            &mut stream,
                            200,
                            "OK",
                            "application/json",
                            &[],
                            out.as_bytes(),
                        );
                    }
                }
            }
        });
        (addr, seen)
    }

    #[test]
    fn rust_proxy_heals_chat_streams_sse_and_exposes_prometheus() {
        let (up_addr, seen) = start_stub_upstream();
        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            anthropic_cache_ttl: Some("1h".to_owned()),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).unwrap();
        let addr = server.addr();

        // 1. Health check
        let health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("200 OK"));
        assert!(health.contains("\"engine\":\"rust-native\""));

        // 2. OpenAI chat auto-healing + canonical tool sort
        let body1 = json!({
            "model": "gpt-4o",
            "seed": 7,
            "messages": [
                {"role": "system", "content": "Static rules.\nrequest_id: req-1\n2026-12-22T15:00:00Z"},
                {"role": "user", "content": "Hello"}
            ],
            "tools": [
                {"type": "function", "function": {"name": "z_fn", "description": "Z", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "a_fn", "description": "A", "parameters": {"type": "object"}}}
            ]
        })
        .to_string();
        let req1 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body1.len(),
            body1
        );
        let resp1 = http_request(addr, &req1);
        assert!(resp1.contains("X-Ctxir-Auto-Healed: true"));
        assert!(resp1.contains("X-Ctxir-Extracted-Count: 2"));

        let captured = seen.lock().unwrap()[0].clone();
        assert_eq!(captured["seed"], 7);
        assert_eq!(captured["tools"][0]["function"]["name"], "a_fn");
        assert!(!captured["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("req-1"));

        // 3. SSE streaming passthrough
        let sse_body = json!({
            "model": "gpt-4o",
            "stream": true,
            "messages": [
                {"role": "system", "content": "Static.\ntrace_id=tr-1"},
                {"role": "user", "content": "Stream"}
            ]
        })
        .to_string();
        let sse_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            sse_body.len(),
            sse_body
        );
        let sse_resp = http_request(addr, &sse_req);
        assert!(sse_resp.contains("data: {\"delta\":\"hi\"}"));
        assert!(sse_resp.contains("[DONE]"));

        // 4. Prometheus metrics endpoint
        let prom = http_request(
            addr,
            "GET /metrics/prometheus HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(prom.contains("text/plain; version=0.0.4; charset=utf-8"));
        assert!(prom.contains("ctxir_proxy_requests_total 2"));
        assert!(prom.contains("ctxir_proxy_healed_requests_total 2"));
        assert!(prom.contains("ctxir_proxy_requests_by_protocol_total{protocol=\"openai\"} 2"));

        // 5. Built-in Web UI (/ui) & interactive playground (POST /ui/inspect)
        let ui_resp = http_request(addr, "GET /ui HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(ui_resp.contains("200 OK"));
        assert!(ui_resp.contains("text/html; charset=utf-8"));
        assert!(ui_resp.contains("Content-Security-Policy:"));
        assert!(ui_resp.contains("ctxir proxy"));

        let inspect_body = json!({
            "path": "/v1/chat/completions",
            "body": {
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": "Policy.\nrequest_id: req-inspect"},
                    {"role": "user", "content": "Check"}
                ]
            }
        })
        .to_string();
        let inspect_req = format!(
            "POST /ui/inspect HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            inspect_body.len(),
            inspect_body
        );
        let inspect_resp = http_request(addr, &inspect_req);
        assert!(inspect_resp.contains("200 OK"));
        assert!(inspect_resp.contains("\"auto_healed\":true"));
        assert!(inspect_resp.contains("request_id: req-inspect"));

        server.shutdown();
    }

    #[test]
    fn rust_proxy_routes_multi_turn_consistently_with_hrw_and_fails_over() {
        let (up1, seen1) = start_stub_upstream();
        let (up2, seen2) = start_stub_upstream();
        // Reserve & immediately close a third port to simulate an unreachable replica for failover.
        let dead_port = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };

        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up1}"),
            upstream_base_urls: vec![format!("http://{up1}"), format!("http://{up2}")],
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).unwrap();
        let addr = server.addr();

        // Turn 1 and Turn 2 share the same pinned system prompt -> must hit the EXACT same replica!
        let turn1 = json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "Shared fleet prompt.\nrequest_id: req-t1"},
                {"role": "user", "content": "First question"}
            ]
        })
        .to_string();
        let turn2 = json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "Shared fleet prompt.\nrequest_id: req-t2"},
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Second question"}
            ]
        })
        .to_string();
        for body in [&turn1, &turn2] {
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let resp = http_request(addr, &req);
            assert!(resp.contains("200 OK"));
            assert!(resp.contains("X-Ctxir-Target-Replica: http://127.0.0.1:"));
        }
        let c1 = seen1.lock().unwrap().len();
        let c2 = seen2.lock().unwrap().len();
        assert_eq!(c1 + c2, 2);
        assert!(
            c1 == 2 || c2 == 2,
            "multi-turn conversation should pin to one HRW replica, got ({c1}, {c2})"
        );
        server.shutdown();

        // Automatic failover when primary replica is unreachable
        let failover_cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://127.0.0.1:{dead_port}"),
            upstream_base_urls: vec![
                format!("http://127.0.0.1:{dead_port}"),
                format!("http://{up1}"),
            ],
            ..ProxyConfig::default()
        };
        let mut fo_server = ProxyServer::start(failover_cfg).unwrap();
        let fo_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            turn1.len(),
            turn1
        );
        let fo_resp = http_request(fo_server.addr(), &fo_req);
        assert!(fo_resp.contains("200 OK"));
        assert!(fo_resp.contains(&format!("X-Ctxir-Target-Replica: http://{up1}")));
        fo_server.shutdown();
    }

    #[test]
    fn rust_proxy_active_health_probe_demotes_dead_replica_proactively() {
        let (up1, _seen1) = start_stub_upstream();
        let dead_port = {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let dead_url = format!("http://127.0.0.1:{dead_port}");
        let live_url = format!("http://{up1}");

        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: dead_url.clone(),
            upstream_base_urls: vec![dead_url.clone(), live_url.clone()],
            health_check_interval_ms: 50,
            health_check_path: String::new(),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).unwrap();
        // Poll until first background probe sweep completes (Windows loopback RST can take ~500ms)
        let expected_dead = format!("ctxir_proxy_replica_healthy{{replica=\"{dead_url}\"}} 0");
        let expected_live = format!("ctxir_proxy_replica_healthy{{replica=\"{live_url}\"}} 1");
        let mut prom = String::new();
        for _ in 0..60 {
            prom = http_request(
                server.addr(),
                "GET /metrics/prometheus HTTP/1.1\r\nHost: localhost\r\n\r\n",
            );
            if prom.contains(&expected_dead) && prom.contains(&expected_live) {
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        assert!(prom.contains(&expected_dead), "missing dead health gauge in: {prom}");
        assert!(prom.contains(&expected_live), "missing live health gauge in: {prom}");

        // Request routes straight to live_url on first attempt -> 0 failover hops!
        let body = json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "Proactive health test."},
                {"role": "user", "content": "Hello"}
            ]
        })
        .to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let resp = http_request(server.addr(), &req);
        assert!(resp.contains("200 OK"));
        assert!(resp.contains(&format!("X-Ctxir-Target-Replica: {live_url}")));

        let prom2 = http_request(
            server.addr(),
            "GET /metrics/prometheus HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(prom2.contains("ctxir_proxy_failover_events_total 0"));
        server.shutdown();
    }

    #[test]
    fn parse_upstream_url_handles_http_https_and_ipv6() {
        let http = parse_upstream_url("http://127.0.0.1:11434/v1/").unwrap();
        assert_eq!(http.scheme, UpstreamScheme::Http);
        assert_eq!(http.server_name, "127.0.0.1");
        assert_eq!(http.connect_addr, "127.0.0.1:11434");
        assert_eq!(http.base_path, "/v1");

        let v6 = parse_upstream_url("http://[::1]:8080/api").unwrap();
        assert_eq!(v6.server_name, "::1");
        assert_eq!(v6.connect_addr, "[::1]:8080");
        assert_eq!(v6.base_path, "/api");

        #[cfg(feature = "tls")]
        {
            let https = parse_upstream_url("https://api.openai.com/v1").unwrap();
            assert_eq!(https.scheme, UpstreamScheme::Https);
            assert_eq!(https.server_name, "api.openai.com");
            assert_eq!(https.connect_addr, "api.openai.com:443");
            assert_eq!(https.host_header, "api.openai.com");
            assert_eq!(https.base_path, "/v1");

            let https_v6 = parse_upstream_url("https://[::1]/v1").unwrap();
            assert_eq!(https_v6.server_name, "::1");
            assert_eq!(https_v6.connect_addr, "[::1]:443");
        }
    }

    #[cfg(feature = "tls")]
    #[test]
    fn rust_proxy_forwards_https_tls_chunked_json_and_sse_and_probes_health() {
        use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
        use rustls::{ServerConfig, ServerConnection};

        // Test-only RFC-5280 Root CA + leaf cert (SAN: 127.0.0.1, localhost; valid 2020..2120).
        const TEST_CA_DER: &[u8] = &[
            0x30, 0x82, 0x01, 0x62, 0x30, 0x82, 0x01, 0x09, 0xa0, 0x03, 0x02, 0x01, 0x02, 0x02,
            0x01, 0x01, 0x30, 0x0a, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02,
            0x30, 0x18, 0x31, 0x16, 0x30, 0x14, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0c, 0x0d, 0x63,
            0x74, 0x78, 0x69, 0x72, 0x2d, 0x74, 0x65, 0x73, 0x74, 0x2d, 0x63, 0x61, 0x30, 0x20,
            0x17, 0x0d, 0x32, 0x30, 0x30, 0x31, 0x30, 0x31, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30,
            0x5a, 0x18, 0x0f, 0x32, 0x31, 0x32, 0x30, 0x30, 0x31, 0x30, 0x31, 0x30, 0x30, 0x30,
            0x30, 0x30, 0x30, 0x5a, 0x30, 0x18, 0x31, 0x16, 0x30, 0x14, 0x06, 0x03, 0x55, 0x04,
            0x03, 0x0c, 0x0d, 0x63, 0x74, 0x78, 0x69, 0x72, 0x2d, 0x74, 0x65, 0x73, 0x74, 0x2d,
            0x63, 0x61, 0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02,
            0x01, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00,
            0x04, 0xb9, 0x44, 0x2a, 0x3f, 0xe4, 0x50, 0x08, 0xf2, 0xb6, 0xfd, 0xd2, 0x8f, 0x56,
            0xcf, 0x9b, 0x5b, 0x17, 0xd9, 0x5d, 0xb0, 0x17, 0x78, 0x5a, 0x9a, 0x83, 0xb2, 0x34,
            0xc1, 0x77, 0x85, 0xf7, 0x97, 0x60, 0xe2, 0x93, 0xb2, 0x4b, 0x58, 0xbf, 0xdb, 0x5b,
            0xd4, 0x76, 0xe0, 0x0e, 0xd8, 0xa8, 0x31, 0xba, 0x32, 0xba, 0x12, 0x56, 0x0b, 0x1a,
            0xe1, 0x4d, 0x3a, 0xd1, 0x1c, 0xfa, 0xa0, 0x49, 0x7e, 0xa3, 0x42, 0x30, 0x40, 0x30,
            0x0f, 0x06, 0x03, 0x55, 0x1d, 0x13, 0x01, 0x01, 0xff, 0x04, 0x05, 0x30, 0x03, 0x01,
            0x01, 0xff, 0x30, 0x0e, 0x06, 0x03, 0x55, 0x1d, 0x0f, 0x01, 0x01, 0xff, 0x04, 0x04,
            0x03, 0x02, 0x01, 0x06, 0x30, 0x1d, 0x06, 0x03, 0x55, 0x1d, 0x0e, 0x04, 0x16, 0x04,
            0x14, 0x82, 0x2c, 0x4b, 0x20, 0x7f, 0x43, 0xdd, 0xd0, 0x0c, 0xe6, 0xff, 0x16, 0x4e,
            0xc9, 0x12, 0x9b, 0xe8, 0xcf, 0xcf, 0x70, 0x30, 0x0a, 0x06, 0x08, 0x2a, 0x86, 0x48,
            0xce, 0x3d, 0x04, 0x03, 0x02, 0x03, 0x47, 0x00, 0x30, 0x44, 0x02, 0x20, 0x6b, 0x5e,
            0xbe, 0xac, 0x99, 0xb3, 0x41, 0x7b, 0xf0, 0xd2, 0xea, 0x4f, 0x36, 0x91, 0x05, 0x82,
            0xc0, 0xfe, 0x39, 0xa3, 0x93, 0x28, 0x9b, 0xf2, 0xd3, 0x4f, 0x9e, 0x63, 0x8b, 0x84,
            0xb6, 0xcb, 0x02, 0x20, 0x1e, 0xbe, 0x5b, 0xa8, 0xef, 0xf7, 0x53, 0x3b, 0xb4, 0xe9,
            0xcf, 0x94, 0xeb, 0x01, 0x20, 0xbc, 0x07, 0xcd, 0x57, 0x3a, 0x84, 0x0c, 0x98, 0xdc,
            0xfb, 0xd1, 0x8e, 0x89, 0x6d, 0xff, 0x90, 0xc1,
        ];
        const TEST_LEAF_CERT_DER: &[u8] = &[
            0x30, 0x82, 0x01, 0xb0, 0x30, 0x82, 0x01, 0x56, 0xa0, 0x03, 0x02, 0x01, 0x02, 0x02,
            0x01, 0x02, 0x30, 0x0a, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02,
            0x30, 0x18, 0x31, 0x16, 0x30, 0x14, 0x06, 0x03, 0x55, 0x04, 0x03, 0x0c, 0x0d, 0x63,
            0x74, 0x78, 0x69, 0x72, 0x2d, 0x74, 0x65, 0x73, 0x74, 0x2d, 0x63, 0x61, 0x30, 0x20,
            0x17, 0x0d, 0x32, 0x30, 0x30, 0x31, 0x30, 0x31, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30,
            0x5a, 0x18, 0x0f, 0x32, 0x31, 0x32, 0x30, 0x30, 0x31, 0x30, 0x31, 0x30, 0x30, 0x30,
            0x30, 0x30, 0x30, 0x5a, 0x30, 0x14, 0x31, 0x12, 0x30, 0x10, 0x06, 0x03, 0x55, 0x04,
            0x03, 0x0c, 0x09, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x68, 0x6f, 0x73, 0x74, 0x30, 0x59,
            0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01, 0x06, 0x08, 0x2a,
            0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00, 0x04, 0x20, 0xd0, 0x38,
            0x31, 0xaa, 0xe7, 0xc6, 0xd0, 0xad, 0x86, 0xd7, 0x35, 0xdd, 0x0a, 0xc4, 0xe0, 0x43,
            0x80, 0xd7, 0x53, 0xc7, 0x45, 0x53, 0x13, 0x31, 0x4f, 0x35, 0x8a, 0xaa, 0xc2, 0x8a,
            0x55, 0x0b, 0x66, 0x31, 0xd0, 0x3d, 0xb2, 0x26, 0x93, 0x30, 0x3a, 0x48, 0x96, 0xe5,
            0xfa, 0xe1, 0x7d, 0x10, 0x56, 0x7b, 0x99, 0x84, 0x10, 0x68, 0x05, 0x8d, 0xc1, 0x71,
            0x57, 0x2b, 0xb4, 0x99, 0x56, 0xa3, 0x81, 0x92, 0x30, 0x81, 0x8f, 0x30, 0x1a, 0x06,
            0x03, 0x55, 0x1d, 0x11, 0x04, 0x13, 0x30, 0x11, 0x87, 0x04, 0x7f, 0x00, 0x00, 0x01,
            0x82, 0x09, 0x6c, 0x6f, 0x63, 0x61, 0x6c, 0x68, 0x6f, 0x73, 0x74, 0x30, 0x0c, 0x06,
            0x03, 0x55, 0x1d, 0x13, 0x01, 0x01, 0xff, 0x04, 0x02, 0x30, 0x00, 0x30, 0x0e, 0x06,
            0x03, 0x55, 0x1d, 0x0f, 0x01, 0x01, 0xff, 0x04, 0x04, 0x03, 0x02, 0x07, 0x80, 0x30,
            0x13, 0x06, 0x03, 0x55, 0x1d, 0x25, 0x04, 0x0c, 0x30, 0x0a, 0x06, 0x08, 0x2b, 0x06,
            0x01, 0x05, 0x05, 0x07, 0x03, 0x01, 0x30, 0x1d, 0x06, 0x03, 0x55, 0x1d, 0x0e, 0x04,
            0x16, 0x04, 0x14, 0xb3, 0x79, 0xff, 0x40, 0x8d, 0x17, 0xc4, 0x2f, 0x65, 0x4b, 0x4a,
            0x82, 0x2f, 0x69, 0xb8, 0x26, 0x98, 0x77, 0xd8, 0x82, 0x30, 0x1f, 0x06, 0x03, 0x55,
            0x1d, 0x23, 0x04, 0x18, 0x30, 0x16, 0x80, 0x14, 0x82, 0x2c, 0x4b, 0x20, 0x7f, 0x43,
            0xdd, 0xd0, 0x0c, 0xe6, 0xff, 0x16, 0x4e, 0xc9, 0x12, 0x9b, 0xe8, 0xcf, 0xcf, 0x70,
            0x30, 0x0a, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02, 0x03, 0x48,
            0x00, 0x30, 0x45, 0x02, 0x21, 0x00, 0xfa, 0x4c, 0xe7, 0x22, 0x02, 0xc7, 0xc4, 0x4f,
            0x2c, 0xfb, 0xe6, 0x99, 0x07, 0xad, 0xd5, 0x64, 0x34, 0xf0, 0xbb, 0x74, 0x0e, 0xb1,
            0xb9, 0xac, 0x93, 0xf6, 0xb4, 0xfc, 0x9e, 0xfa, 0xa7, 0x9f, 0x02, 0x20, 0x12, 0x46,
            0x32, 0x1b, 0x4f, 0xec, 0x96, 0xa3, 0xac, 0x1d, 0xa3, 0x54, 0x50, 0xcc, 0x46, 0x89,
            0x5c, 0x71, 0x0a, 0xcc, 0xfd, 0x3f, 0xd8, 0x47, 0x5f, 0xec, 0x54, 0xe5, 0xda, 0xb5,
            0x85, 0x5f,
        ];
        const TEST_LEAF_KEY_DER: &[u8] = &[
            0x30, 0x81, 0x87, 0x02, 0x01, 0x00, 0x30, 0x13, 0x06, 0x07, 0x2a, 0x86, 0x48, 0xce,
            0x3d, 0x02, 0x01, 0x06, 0x08, 0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07, 0x04,
            0x6d, 0x30, 0x6b, 0x02, 0x01, 0x01, 0x04, 0x20, 0x68, 0x42, 0xca, 0xd9, 0x35, 0x12,
            0xcf, 0xea, 0x28, 0x93, 0xa4, 0xf6, 0x18, 0x5c, 0x59, 0xa9, 0x62, 0x68, 0xe5, 0xa4,
            0xb0, 0xe1, 0xd4, 0x6d, 0x4c, 0x23, 0x63, 0x2e, 0x19, 0xca, 0x3f, 0xa5, 0xa1, 0x44,
            0x03, 0x42, 0x00, 0x04, 0x20, 0xd0, 0x38, 0x31, 0xaa, 0xe7, 0xc6, 0xd0, 0xad, 0x86,
            0xd7, 0x35, 0xdd, 0x0a, 0xc4, 0xe0, 0x43, 0x80, 0xd7, 0x53, 0xc7, 0x45, 0x53, 0x13,
            0x31, 0x4f, 0x35, 0x8a, 0xaa, 0xc2, 0x8a, 0x55, 0x0b, 0x66, 0x31, 0xd0, 0x3d, 0xb2,
            0x26, 0x93, 0x30, 0x3a, 0x48, 0x96, 0xe5, 0xfa, 0xe1, 0x7d, 0x10, 0x56, 0x7b, 0x99,
            0x84, 0x10, 0x68, 0x05, 0x8d, 0xc1, 0x71, 0x57, 0x2b, 0xb4, 0x99, 0x56,
        ];

        let provider = tls_crypto_provider();
        let ca_cert = CertificateDer::from(TEST_CA_DER.to_vec());
        let leaf_cert = CertificateDer::from(TEST_LEAF_CERT_DER.to_vec());
        let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(TEST_LEAF_KEY_DER.to_vec()));
        let server_cfg = Arc::new(
            ServerConfig::builder_with_provider(Arc::clone(&provider))
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_no_client_auth()
                .with_single_cert(vec![leaf_cert, ca_cert.clone()], key)
                .unwrap(),
        );

        let mut root_store = RootCertStore::empty();
        root_store.add(ca_cert).unwrap();
        let mut client_cfg = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(root_store)
            .with_no_client_auth();
        client_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
        let client_cfg = Arc::new(client_cfg);

        // Start a real local HTTPS upstream returning Transfer-Encoding: chunked responses.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let tls_addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
        let seen_clone = Arc::clone(&seen);
        let srv_cfg_clone = Arc::clone(&server_cfg);

        thread::spawn(move || {
            for tcp in listener.incoming().flatten() {
                let sc = Arc::clone(&srv_cfg_clone);
                let seen_req = Arc::clone(&seen_clone);
                thread::spawn(move || {
                    let Ok(conn) = ServerConnection::new(sc) else {
                        return;
                    };
                    let mut tls = StreamOwned::new(conn, tcp);
                    let mut reader = BufReader::new(&mut tls);
                    let mut req_line = String::new();
                    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                        return;
                    }
                    let mut content_len = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
                            break;
                        }
                        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
                        if trimmed.is_empty() {
                            break;
                        }
                        if let Some((k, v)) = trimmed.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                content_len = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    let mut body = vec![0u8; content_len];
                    if content_len > 0 && reader.read_exact(&mut body).is_err() {
                        return;
                    }
                    drop(reader);

                    if req_line.starts_with("GET /health") {
                        let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}";
                        let _ = tls.write_all(resp.as_bytes());
                        let _ = tls.flush();
                        return;
                    }

                    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    let is_stream = parsed
                        .get("stream")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    seen_req.lock().unwrap().push(parsed);

                    if is_stream {
                        let c1 = "data: {\"delta\":\"tls-hi\"}\n\n";
                        let c2 = "data: [DONE]\n\n";
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                            c1.len(),
                            c1,
                            c2.len(),
                            c2
                        );
                        let _ = tls.write_all(resp.as_bytes());
                    } else {
                        let p1 = "{\"tls\":";
                        let p2 = "true,\"ok\":1}";
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                            p1.len(),
                            p1,
                            p2.len(),
                            p2
                        );
                        let _ = tls.write_all(resp.as_bytes());
                    }
                    let _ = tls.flush();
                });
            }
        });

        let https_url = format!("https://{tls_addr}");
        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: https_url.clone(),
            health_check_interval_ms: 50,
            health_check_path: "/health".to_owned(),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start_with_tls_config(cfg, client_cfg).unwrap();
        let addr = server.addr();

        // 1. Health reports tls_enabled=true and healthy HTTPS upstream.
        let health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("\"tls_enabled\":true"));
        assert!(health.contains(&format!("\"{https_url}\":true")));

        // 2. Chunked JSON over HTTPS is healed and cleanly de-chunked.
        let req_body = json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "Cloud TLS rules.\nrequest_id: req-tls-1"},
                {"role": "user", "content": "Hello over TLS"}
            ]
        })
        .to_string();
        let req1 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            req_body.len(),
            req_body
        );
        let resp1 = http_request(addr, &req1);
        assert!(resp1.contains("200 OK"), "unexpected resp1: {resp1}");
        assert!(resp1.contains("X-Ctxir-Auto-Healed: true"));
        let (_, json_body) = resp1.split_once("\r\n\r\n").unwrap();
        let decoded: Value = serde_json::from_str(json_body).expect("de-chunked valid JSON");
        assert_eq!(decoded["tls"], true);
        assert_eq!(decoded["ok"], 1);
        assert!(!seen.lock().unwrap()[0]["messages"][0]["content"]
            .as_str()
            .unwrap()
            .contains("req-tls-1"));

        // 3. Chunked SSE over HTTPS streams decoded events without hex chunk framing.
        let sse_body = json!({
            "model": "gpt-4o",
            "stream": true,
            "messages": [
                {"role": "system", "content": "Cloud TLS rules.\nrequest_id: req-tls-2"},
                {"role": "user", "content": "Stream over TLS"}
            ]
        })
        .to_string();
        let req2 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            sse_body.len(),
            sse_body
        );
        let resp2 = http_request(addr, &req2);
        assert!(resp2.contains("200 OK"));
        let (_, sse_payload) = resp2.split_once("\r\n\r\n").unwrap();
        assert_eq!(sse_payload, "data: {\"delta\":\"tls-hi\"}\n\ndata: [DONE]\n\n");

        // 4. Active HTTPS health probe keeps replica healthy in Prometheus metrics.
        thread::sleep(Duration::from_millis(120));
        let prom = http_request(
            addr,
            "GET /metrics/prometheus HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(prom.contains(&format!(
            "ctxir_proxy_replica_healthy{{replica=\"{https_url}\"}} 1"
        )));
        assert!(prom.contains("ctxir_proxy_healed_requests_total 2"));

        server.shutdown();

        // 5. End-to-end custom PEM CA bundle (`--ca-cert` / `CTXIR_CA_CERT`) via normal `ProxyServer::start`
        fn encode_base64(bytes: &[u8]) -> String {
            const TABLE: &[u8; 64] =
                b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
            for chunk in bytes.chunks(3) {
                let b0 = chunk[0] as u32;
                let b1 = *chunk.get(1).unwrap_or(&0) as u32;
                let b2 = *chunk.get(2).unwrap_or(&0) as u32;
                let n = (b0 << 16) | (b1 << 8) | b2;
                out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
                out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
                out.push(if chunk.len() > 1 {
                    TABLE[((n >> 6) & 0x3f) as usize] as char
                } else {
                    '='
                });
                out.push(if chunk.len() > 2 {
                    TABLE[(n & 0x3f) as usize] as char
                } else {
                    '='
                });
            }
            out
        }

        let pem_path = std::env::temp_dir().join(format!(
            "ctxir_test_ca_{}.pem",
            std::process::id()
        ));
        let pem_contents = format!(
            "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
            encode_base64(TEST_CA_DER)
        );
        std::fs::write(&pem_path, &pem_contents).unwrap();

        // Invalid CA path fails fast at startup
        let bad_cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: https_url.clone(),
            ca_cert_path: Some(pem_path.with_extension("missing.pem").display().to_string()),
            ..ProxyConfig::default()
        };
        assert!(ProxyServer::start(bad_cfg).is_err());

        // Valid custom CA PEM trusts the loopback TLS server directly via `ProxyServer::start`
        let ca_cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: https_url.clone(),
            ca_cert_path: Some(pem_path.display().to_string()),
            ..ProxyConfig::default()
        };
        let mut ca_server = ProxyServer::start(ca_cfg).unwrap();
        let ca_health = http_request(
            ca_server.addr(),
            "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(ca_health.contains("\"custom_ca_loaded\":true"));
        let ca_resp = http_request(ca_server.addr(), &req1);
        assert!(ca_resp.contains("200 OK"), "custom CA forward failed: {ca_resp}");
        assert!(ca_resp.contains("X-Ctxir-Auto-Healed: true"));
        ca_server.shutdown();
        let _ = std::fs::remove_file(&pem_path);
    }

    #[test]
    fn rust_proxy_exports_otlp_json_spans_non_blocking() {
        let (up_addr, _seen) = start_stub_upstream();

        // Start a stub local OpenTelemetry OTLP/JSON collector at /v1/traces
        let otel_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let otel_addr = otel_listener.local_addr().unwrap();
        let otel_received: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let otel_clone = Arc::clone(&otel_received);
        thread::spawn(move || {
            for stream in otel_listener.incoming().flatten() {
                let mut stream = stream;
                if let Ok(Some(ParsedHttpRequest { path, body, .. })) =
                    read_http_request(&stream, 1024 * 1024)
                {
                    if path == "/v1/traces" {
                        if let Ok(v) = serde_json::from_slice::<Value>(&body) {
                            otel_clone.lock().unwrap().push(v);
                        }
                    }
                    let _ = write_simple_response(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        &[],
                        b"{}",
                    );
                }
            }
        });

        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            otlp_endpoint: Some(format!("http://{otel_addr}/v1/traces")),
            otlp_service_name: "ctxir-rust-otel-test".to_owned(),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).unwrap();
        let addr = server.addr();

        let health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("\"otlp_enabled\":true"));

        let body = json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "Secret internal prompt.\nrequest_id: req-otel-99"},
                {"role": "user", "content": "Never leak this user prompt"}
            ]
        })
        .to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let resp = http_request(addr, &req);
        assert!(resp.contains("200 OK"));
        assert!(resp.contains("X-Ctxir-Auto-Healed: true"));

        // Wait briefly for background OTLP worker thread to push the span
        for _ in 0..40 {
            if !otel_received.lock().unwrap().is_empty() {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }

        let spans_docs = otel_received.lock().unwrap().clone();
        assert_eq!(spans_docs.len(), 1);
        let doc = &spans_docs[0];
        let raw_doc = doc.to_string();
        assert!(raw_doc.contains("ctxir-rust-otel-test"));
        assert!(raw_doc.contains("ctxir.proxy_request"));
        assert!(raw_doc.contains("gpt-4o"));
        assert!(!raw_doc.contains("Secret internal prompt"));
        assert!(!raw_doc.contains("Never leak this user prompt"));

        let prom = http_request(
            addr,
            "GET /metrics/prometheus HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(prom.contains("ctxir_proxy_otlp_spans_exported_total 1"));
        assert!(prom.contains("ctxir_proxy_otlp_export_errors_total 0"));
        server.shutdown();
    }

    #[test]
    fn rust_proxy_sends_otlp_auth_headers_and_enforces_per_tenant_rate_limit() {
        let (up_addr, _seen) = start_stub_upstream();

        // Capture OTLP request headers on stub collector
        type HeaderList = Vec<(String, String)>;
        let otel_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let otel_addr = otel_listener.local_addr().unwrap();
        let otel_hdrs: Arc<Mutex<Vec<HeaderList>>> = Arc::new(Mutex::new(Vec::new()));
        let otel_hdrs_clone = Arc::clone(&otel_hdrs);
        thread::spawn(move || {
            for stream in otel_listener.incoming().flatten() {
                let mut stream = stream;
                if let Ok(Some(ParsedHttpRequest { headers, .. })) =
                    read_http_request(&stream, 1024 * 1024)
                {
                    otel_hdrs_clone.lock().unwrap().push(headers);
                    let _ = write_simple_response(
                        &mut stream,
                        200,
                        "OK",
                        "application/json",
                        &[],
                        b"{}",
                    );
                }
            }
        });

        let parsed_hdrs = parse_otlp_headers(
            "Authorization=Bearer secret-saas-tok==, X-Honeycomb-Team=team-42",
        );
        assert_eq!(parsed_hdrs.len(), 2);
        assert_eq!(parsed_hdrs[0].1, "Bearer secret-saas-tok==");

        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            otlp_endpoint: Some(format!("http://{otel_addr}/v1/traces")),
            otlp_headers: parsed_hdrs,
            rate_limit_rpm: 60,
            rate_limit_burst: 2,
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).unwrap();
        let addr = server.addr();

        // Health reports rate_limit_rpm and NEVER leaks OTLP auth header values
        let health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("\"rate_limit_rpm\":60"));
        assert!(!health.contains("secret-saas-tok"));

        let body = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Ping"}]
        })
        .to_string();
        let req_a = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Tenant: tenant-alpha\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let req_b = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Tenant: tenant-beta\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );

        // Tenant alpha: 2 burst requests allowed, 3rd hits HTTP 429 Too Many Requests!
        let r1 = http_request(addr, &req_a);
        assert!(r1.contains("200 OK"));
        assert!(r1.contains("X-RateLimit-Limit: 60"));
        assert!(r1.contains("X-RateLimit-Remaining: 1"));

        let r2 = http_request(addr, &req_a);
        assert!(r2.contains("200 OK"));
        assert!(r2.contains("X-RateLimit-Remaining: 0"));

        let r3 = http_request(addr, &req_a);
        assert!(r3.contains("429 Too Many Requests"), "expected 429, got: {r3}");
        assert!(r3.contains("Retry-After:"));
        assert!(r3.contains("X-RateLimit-Remaining: 0"));

        // Tenant beta has an independent bucket -> still succeeds with 200 OK!
        let rb = http_request(addr, &req_b);
        assert!(rb.contains("200 OK"));

        // Wait for OTLP exporter to deliver headers and check SaaS auth headers
        for _ in 0..40 {
            if !otel_hdrs.lock().unwrap().is_empty() {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        let captured = otel_hdrs.lock().unwrap();
        assert!(!captured.is_empty());
        assert!(captured[0]
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("authorization") && v == "Bearer secret-saas-tok=="));
        assert!(captured[0]
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("x-honeycomb-team") && v == "team-42"));

        let prom = http_request(
            addr,
            "GET /metrics/prometheus HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(prom.contains("ctxir_proxy_rate_limited_requests_total 1"));
        assert!(!prom.contains("secret-saas-tok"));
        server.shutdown();
    }

    #[test]
    fn rust_proxy_enforces_inbound_auth_and_per_tenant_daily_token_quota() {
        let (up_addr, _seen) = start_stub_upstream();
        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            proxy_api_key: Some("proxy-master-secret-99".to_owned()),
            tenant_daily_tokens: 50,
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).unwrap();
        let addr = server.addr();

        // /health stays accessible for Kubernetes probes and NEVER leaks the proxy API key
        let health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("200 OK"));
        assert!(health.contains("\"proxy_auth_enabled\":true"));
        assert!(health.contains("\"tenant_daily_tokens\":50"));
        assert!(!health.contains("proxy-master-secret-99"));

        let small_body = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello world"}]
        })
        .to_string();

        // 1. Missing API key -> HTTP 401 Unauthorized
        let unauth_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            small_body.len(),
            small_body
        );
        let unauth_resp = http_request(addr, &unauth_req);
        assert!(unauth_resp.contains("401 Unauthorized"), "got: {unauth_resp}");
        assert!(unauth_resp.contains("WWW-Authenticate: Bearer"));

        // 2. Valid X-Ctxir-Api-Key + independent upstream Authorization header -> 200 OK + quota headers
        let auth_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: proxy-master-secret-99\r\nAuthorization: Bearer sk-upstream-only\r\nX-Ctxir-Tenant: acme\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            small_body.len(),
            small_body
        );
        let ok_resp = http_request(addr, &auth_req);
        assert!(ok_resp.contains("200 OK"), "got: {ok_resp}");
        assert!(ok_resp.contains("X-Ctxir-Tenant-Tokens-Limit: 50"));
        assert!(ok_resp.contains("X-Ctxir-Tenant-Tokens-Used:"));

        // 3. Large request exceeding tenant `acme` remaining daily cap -> HTTP 429 Too Many Requests!
        let big_body = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "This prompt has way more than fifteen calibrated tokens so it must exceed the daily cap immediately for tenant acme."}]
        })
        .to_string();
        let big_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: proxy-master-secret-99\r\nX-Ctxir-Tenant: acme\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            big_body.len(),
            big_body
        );
        let quota_resp = http_request(addr, &big_req);
        assert!(quota_resp.contains("429 Too Many Requests"), "got: {quota_resp}");
        assert!(quota_resp.contains("tenant daily token quota exceeded"));
        assert!(quota_resp.contains("Retry-After:"));

        // 4. Separate tenant `globex` still succeeds with its own fresh quota!
        let globex_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer proxy-master-secret-99\r\nX-Ctxir-Tenant: globex\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            small_body.len(),
            small_body
        );
        let globex_resp = http_request(addr, &globex_req);
        assert!(globex_resp.contains("200 OK"), "got: {globex_resp}");

        // 5. Prometheus exposes unauthorized, quota_exceeded, and per-tenant token gauge
        let prom = http_request(
            addr,
            "GET /metrics/prometheus HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(prom.contains("ctxir_proxy_unauthorized_requests_total 1"));
        assert!(prom.contains("ctxir_proxy_quota_exceeded_requests_total 1"));
        assert!(prom.contains("ctxir_proxy_tenant_tokens_today{tenant=\"acme\"}"));
        assert!(prom.contains("ctxir_proxy_tenant_tokens_today{tenant=\"globex\"}"));
        assert!(!prom.contains("proxy-master-secret-99"));
        server.shutdown();
    }

    #[test]
    fn rust_proxy_serves_openapi_spec_and_optional_cors() {
        let (up_addr, _seen) = start_stub_upstream();
        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            cors_allow_origin: Some("https://app.example.com".to_owned()),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).unwrap();
        let addr = server.addr();

        // 1. GET /openapi.json returns valid OpenAPI 3.1.0 with CORS headers
        let spec_resp = http_request(addr, "GET /openapi.json HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(spec_resp.contains("200 OK"));
        assert!(spec_resp.contains("Access-Control-Allow-Origin: https://app.example.com"));
        let (_, spec_body) = spec_resp.split_once("\r\n\r\n").unwrap();
        let spec: Value = serde_json::from_str(spec_body).expect("valid OpenAPI JSON");
        assert_eq!(spec["openapi"], "3.1.0");
        assert!(spec["paths"]["/v1/chat/completions"].is_object());
        assert!(spec["paths"]["/ui/inspect"].is_object());

        // 2. OPTIONS preflight returns 204 No Content with full CORS headers
        let opt_resp = http_request(
            addr,
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://app.example.com\r\n\r\n",
        );
        assert!(opt_resp.contains("204 No Content"), "got: {opt_resp}");
        assert!(opt_resp.contains("Access-Control-Allow-Origin: https://app.example.com"));
        assert!(opt_resp.contains("Access-Control-Allow-Headers:"));
        assert!(opt_resp.contains("X-Ctxir-Api-Key"));

        // 3. /health reports cors_enabled: true
        let health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("\"cors_enabled\":true"));
        server.shutdown();
    }

    #[test]
    fn pure_rust_hmac_sha256_matches_rfc4231_test_vectors() {
        // RFC 4231 Test Case 1
        let key1 = [0x0bu8; 20];
        assert_eq!(
            hmac_sha256_hex(&key1, b"Hi There"),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        // RFC 4231 Test Case 2
        assert_eq!(
            hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?"),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // RFC 4231 Test Case 6 (key > 64 bytes -> hashed down to 32 bytes first)
        let key6 = [0xaau8; 131];
        assert_eq!(
            hmac_sha256_hex(&key6, b"Test Using Larger Than Block-Size Key - Hash Key First"),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn rust_proxy_enforces_policy_tiers_model_allowlist_and_signed_webhooks() {
        let (up_addr, _seen) = start_stub_upstream();

        // Start a stub webhook receiver capturing (event_header, sig_header, raw_body)
        type CapturedWebhooks = Arc<Mutex<Vec<(String, String, Vec<u8>)>>>;
        let wh_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let wh_addr = wh_listener.local_addr().unwrap();
        let captured: CapturedWebhooks = Arc::new(Mutex::new(Vec::new()));
        let cap_clone = Arc::clone(&captured);
        thread::spawn(move || {
            for stream in wh_listener.incoming().flatten() {
                if let Ok(Some(req)) = read_http_request(&stream, 1024 * 1024) {
                    let ev = req
                        .headers
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("x-ctxir-event"))
                        .map(|(_, v)| v.clone())
                        .unwrap_or_default();
                    let sig = req
                        .headers
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("x-ctxir-signature-256"))
                        .map(|(_, v)| v.clone())
                        .unwrap_or_default();
                    if let Ok(mut guard) = cap_clone.lock() {
                        guard.push((ev, sig, req.body));
                    }
                    let mut s = stream;
                    let _ = write_simple_response(&mut s, 200, "OK", "application/json", &[], b"{}");
                }
            }
        });

        let policy_path = std::env::temp_dir().join(format!(
            "ctxir_policy_test_{}.json",
            unix_time_nanos()
        ));
        let policy_json = json!({
            "default": {
                "rpm": 120,
                "burst": 10,
                "daily_tokens": 50,
                "allowed_models": ["gpt-4o-mini", "claude-3-*"]
            },
            "tenants": {
                "enterprise": {
                    "rpm": 1000,
                    "daily_tokens": 50000,
                    "allowed_models": []
                }
            }
        })
        .to_string();
        std::fs::write(&policy_path, policy_json).unwrap();

        let wh_secret = "whsec_super_secret_signing_key_42";
        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            policy_file: Some(policy_path.to_string_lossy().into_owned()),
            webhook_url: Some(format!("http://{wh_addr}/hooks/ctxir")),
            webhook_secret: Some(wh_secret.to_owned()),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).unwrap();
        let addr = server.addr();

        // /health reports policy_loaded & webhook_enabled and NEVER leaks webhook_secret
        let health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("\"policy_loaded\":true"));
        assert!(health.contains("\"webhook_enabled\":true"));
        assert!(!health.contains(wh_secret));

        // 1. Free-tier tenant requesting disallowed model -> HTTP 403 Forbidden
        let forbidden_body = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let forbidden_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Tenant: free-user\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            forbidden_body.len(),
            forbidden_body
        );
        let forbidden_resp = http_request(addr, &forbidden_req);
        assert!(
            forbidden_resp.contains("403 Forbidden"),
            "got: {forbidden_resp}"
        );
        assert!(forbidden_resp.contains("model not allowed for tenant policy"));

        // 2. Enterprise tenant requesting gpt-4o -> allowed (empty allowlist overrides default) & 50k token limit
        let ent_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Tenant: enterprise\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            forbidden_body.len(),
            forbidden_body
        );
        let ent_resp = http_request(addr, &ent_req);
        assert!(ent_resp.contains("200 OK"), "got: {ent_resp}");
        assert!(ent_resp.contains("X-Ctxir-Tenant-Tokens-Limit: 50000"));

        // 3. Free-tier tenant requesting wildcard-matched model `claude-3-haiku` over 50-token daily cap -> 429 quota_exceeded
        let big_body = json!({
            "model": "claude-3-haiku",
            "messages": [{"role": "user", "content": "This prompt is intentionally repeated and padded with plenty of words so that the calibrated token estimator reliably exceeds the fifty token default tier quota on the very first request, guaranteeing an immediate HTTP 429 quota_exceeded response and signed webhook emission for verification."}]
        })
        .to_string();
        let big_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Tenant: free-user\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            big_body.len(),
            big_body
        );
        let quota_resp = http_request(addr, &big_req);
        assert!(
            quota_resp.contains("429 Too Many Requests"),
            "got: {quota_resp}"
        );

        // Wait up to 2s for background webhook worker to deliver both events
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if captured.lock().map(|v| v.len()).unwrap_or(0) >= 2 {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }

        let events = captured.lock().unwrap().clone();
        assert!(events.len() >= 2, "expected >=2 webhook events, got {}", events.len());
        let event_names: Vec<&str> = events.iter().map(|(ev, _, _)| ev.as_str()).collect();
        assert!(event_names.contains(&"policy_denied"), "events: {event_names:?}");
        assert!(event_names.contains(&"quota_exceeded"), "events: {event_names:?}");
        for (ev, sig, raw_body) in &events {
            let expected_sig = format!("sha256={}", hmac_sha256_hex(wh_secret.as_bytes(), raw_body));
            assert_eq!(sig, &expected_sig, "HMAC signature mismatch for event {ev}");
            let parsed: Value = serde_json::from_slice(raw_body).unwrap();
            assert_eq!(parsed["event"], *ev);
        }

        let prom = http_request(
            addr,
            "GET /metrics/prometheus HTTP/1.1\r\nHost: localhost\r\n\r\n",
        );
        assert!(prom.contains("ctxir_proxy_policy_denied_requests_total 1"));
        assert!(prom.contains("ctxir_proxy_quota_exceeded_requests_total 1"));
        assert!(prom.contains("ctxir_proxy_webhooks_delivered_total 2"));
        assert!(!prom.contains(wh_secret));

        server.shutdown();
        let _ = std::fs::remove_file(&policy_path);
    }

    #[test]
    fn rust_proxy_hot_reloads_policy_via_admin_and_watch_and_persists_quota_state() {
        let (up_addr, _seen) = start_stub_upstream();
        let uniq = unix_time_nanos();
        let policy_path = std::env::temp_dir().join(format!("ctxir_hot_policy_{uniq}.json"));
        let state_path = std::env::temp_dir().join(format!("ctxir_quota_state_{uniq}.json"));

        std::fs::write(
            &policy_path,
            json!({
                "default": { "daily_tokens": 500, "allowed_models": ["gpt-4o-mini"] },
                "tenants": {
                    "acme": { "daily_tokens": 500, "allowed_models": ["gpt-4o-mini"] }
                }
            })
            .to_string(),
        )
        .unwrap();

        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            proxy_api_key: Some("admin-key-88".to_owned()),
            policy_file: Some(policy_path.to_string_lossy().into_owned()),
            policy_watch_interval_ms: 50,
            state_file: Some(state_path.to_string_lossy().into_owned()),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg.clone()).unwrap();
        let addr = server.addr();

        let health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("\"policy_watch_enabled\":true"));
        assert!(health.contains("\"state_file_enabled\":true"));

        // 1. Unauthenticated POST /admin/policy/reload -> 401
        let unauth = http_request(
            addr,
            "POST /admin/policy/reload HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(unauth.contains("401 Unauthorized"), "got: {unauth}");

        // 2. Initial policy blocks gpt-4o (403) and allows gpt-4o-mini (200) -> persists quota usage
        let body_4o = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hello world"}]
        })
        .to_string();
        let body_mini = json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello world"}]
        })
        .to_string();
        let req_4o = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: admin-key-88\r\nX-Ctxir-Tenant: acme\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body_4o.len(),
            body_4o
        );
        let req_mini = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: admin-key-88\r\nX-Ctxir-Tenant: acme\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body_mini.len(),
            body_mini
        );
        assert!(http_request(addr, &req_4o).contains("403 Forbidden"));
        let mini_resp = http_request(addr, &req_mini);
        assert!(mini_resp.contains("200 OK"), "got: {mini_resp}");
        assert!(mini_resp.contains("X-Ctxir-Tenant-Tokens-Limit: 500"));

        // 3. Upgrade acme's policy on disk & trigger authenticated POST /admin/policy/reload
        std::fs::write(
            &policy_path,
            json!({
                "default": { "daily_tokens": 500, "allowed_models": ["gpt-4o-mini"] },
                "tenants": {
                    "acme": { "daily_tokens": 1200, "allowed_models": ["gpt-4o", "gpt-4o-mini"] }
                }
            })
            .to_string(),
        )
        .unwrap();
        let reload_req = "POST /admin/policy/reload HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: admin-key-88\r\nContent-Length: 0\r\n\r\n";
        let reload_resp = http_request(addr, reload_req);
        assert!(reload_resp.contains("200 OK"), "got: {reload_resp}");
        assert!(reload_resp.contains("\"reloaded\":true"));

        // acme can now use gpt-4o immediately with 1200 limit
        let ok_4o = http_request(addr, &req_4o);
        assert!(ok_4o.contains("200 OK"), "got: {ok_4o}");
        assert!(ok_4o.contains("X-Ctxir-Tenant-Tokens-Limit: 1200"));

        // 4. Corrupt policy JSON -> POST /admin/policy/reload returns 422 AND preserves active policy!
        std::fs::write(&policy_path, "{broken json").unwrap();
        let bad_reload = http_request(addr, reload_req);
        assert!(
            bad_reload.contains("422 Unprocessable Entity"),
            "got: {bad_reload}"
        );
        assert!(http_request(addr, &req_4o).contains("200 OK"));

        // 5. Write valid policy with daily_tokens=2500 and wait for background file watcher to auto-reload
        std::fs::write(
            &policy_path,
            json!({
                "tenants": {
                    "acme": { "daily_tokens": 2500, "allowed_models": ["gpt-4o", "gpt-4o-mini"] }
                }
            })
            .to_string(),
        )
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut watched_ok = false;
        while Instant::now() < deadline {
            let r = http_request(addr, &req_4o);
            if r.contains("X-Ctxir-Tenant-Tokens-Limit: 2500") {
                watched_ok = true;
                break;
            }
            thread::sleep(Duration::from_millis(40));
        }
        assert!(watched_ok, "background policy watcher did not auto-reload");

        // Capture metrics before restart
        let m_before = http_request(addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (_, m_body) = m_before.split_once("\r\n\r\n").unwrap();
        let snap_before: Value = serde_json::from_str(m_body).unwrap();
        let used_before = snap_before["tenant_tokens_today"]["acme"].as_u64().unwrap();
        assert!(used_before > 0);
        assert!(snap_before["policy_reloads"].as_u64().unwrap() >= 2);
        assert!(snap_before["policy_reload_errors"].as_u64().unwrap() >= 1);

        server.shutdown();

        // 6. Restart brand-new ProxyServer pointing at the same state_file -> usage is restored!
        let mut server2 = ProxyServer::start(cfg).unwrap();
        let addr2 = server2.addr();
        let m_after = http_request(addr2, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (_, m2_body) = m_after.split_once("\r\n\r\n").unwrap();
        let snap_after: Value = serde_json::from_str(m2_body).unwrap();
        assert_eq!(
            snap_after["tenant_tokens_today"]["acme"].as_u64(),
            Some(used_before)
        );
        server2.shutdown();

        let _ = std::fs::remove_file(&policy_path);
        let _ = std::fs::remove_file(&state_path);
    }

    #[test]
    fn rust_proxy_admin_policy_and_tenants_governance_api() {
        let (up_addr, _seen) = start_stub_upstream();
        let uniq = unix_time_nanos();
        let policy_path = std::env::temp_dir().join(format!("ctxir_admin_gov_{uniq}.json"));
        std::fs::write(
            &policy_path,
            json!({
                "default": { "rpm": 60, "burst": 10, "daily_tokens": 1000, "allowed_models": ["gpt-4o-mini"] },
                "tenants": {
                    "enterprise": { "rpm": 600, "daily_tokens": 50000, "allowed_models": [] }
                }
            })
            .to_string(),
        )
        .unwrap();

        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            proxy_api_key: Some("gov-admin-secret-30".to_owned()),
            policy_file: Some(policy_path.to_string_lossy().into_owned()),
            webhook_secret: Some("whsec_never_expose_me".to_owned()),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).unwrap();
        let addr = server.addr();

        // 1. Both admin introspection routes require proxy auth
        assert!(http_request(addr, "GET /admin/policy HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .contains("401 Unauthorized"));
        assert!(http_request(addr, "GET /admin/tenants HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .contains("401 Unauthorized"));

        // 2. Make one request as tenant `starter` (inherits default policy)
        let body = json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Hello governance"}]
        })
        .to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: gov-admin-secret-30\r\nX-Ctxir-Tenant: starter\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        assert!(http_request(addr, &req).contains("200 OK"));

        // 3. Authenticated GET /admin/policy returns sanitized policy config with zero secret leakage
        let pol_resp = http_request(
            addr,
            "GET /admin/policy HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: gov-admin-secret-30\r\n\r\n",
        );
        assert!(pol_resp.contains("200 OK"), "got: {pol_resp}");
        assert!(!pol_resp.contains("gov-admin-secret-30"));
        assert!(!pol_resp.contains("whsec_never_expose_me"));
        let (_, pol_body) = pol_resp.split_once("\r\n\r\n").unwrap();
        let pol_json: Value = serde_json::from_str(pol_body).unwrap();
        assert_eq!(pol_json["policy_loaded"], true);
        assert_eq!(pol_json["default"]["daily_tokens"], 1000);
        assert_eq!(pol_json["tenants"]["enterprise"]["daily_tokens"], 50000);

        // 4. Authenticated GET /admin/tenants merges configured + active tenants with utilization metrics
        let ten_resp = http_request(
            addr,
            "GET /admin/tenants HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: gov-admin-secret-30\r\n\r\n",
        );
        assert!(ten_resp.contains("200 OK"), "got: {ten_resp}");
        let (_, ten_body) = ten_resp.split_once("\r\n\r\n").unwrap();
        let ten_json: Value = serde_json::from_str(ten_body).unwrap();
        assert_eq!(ten_json["tenant_count"], 2);
        let tenants = ten_json["tenants"].as_array().unwrap();
        assert_eq!(tenants[0]["tenant"], "enterprise");
        assert_eq!(tenants[0]["tokens_used_today"], 0);
        assert_eq!(tenants[0]["daily_tokens_limit"], 50000);
        assert_eq!(tenants[1]["tenant"], "starter");
        assert!(tenants[1]["tokens_used_today"].as_u64().unwrap() > 0);
        assert_eq!(tenants[1]["daily_tokens_limit"], 1000);
        assert!(tenants[1]["quota_utilization_ratio"].as_f64().unwrap() > 0.0);

        server.shutdown();
        let _ = std::fs::remove_file(&policy_path);
    }

    #[test]
    fn rust_proxy_attributes_per_tenant_usd_cost_and_cache_savings_across_restarts() {
        let (up_addr, _seen) = start_stub_upstream();
        let uniq = unix_time_nanos();
        let state_path = std::env::temp_dir().join(format!("ctxir_cost_state_{uniq}.json"));
        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            state_file: Some(state_path.to_string_lossy().into_owned()),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg.clone()).unwrap();
        let addr = server.addr();

        // Large repeated system prompt (>16 tokens) so turn 2 achieves strong KV-cache dollar savings!
        let long_sys = "You are a deterministic enterprise cloud infrastructure assistant. ".repeat(12);
        let turn1 = json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": format!("{long_sys}\nrequest_id: req-cost-1")},
                {"role": "user", "content": "Turn 1 check."}
            ]
        })
        .to_string();
        let turn2 = json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": format!("{long_sys}\nrequest_id: req-cost-2")},
                {"role": "user", "content": "Turn 2 follow-up."}
            ]
        })
        .to_string();

        for body in [&turn1, &turn2] {
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Tenant: acme-finops\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let resp = http_request(addr, &req);
            assert!(resp.contains("200 OK"), "got: {resp}");
            assert!(resp.contains("X-Ctxir-Est-Cost-Usd:"));
            assert!(resp.contains("X-Ctxir-Est-Savings-Usd:"));
        }

        // Verify /admin/tenants reports positive USD cost & cache savings for acme-finops
        let ten_resp = http_request(addr, "GET /admin/tenants HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (_, ten_body) = ten_resp.split_once("\r\n\r\n").unwrap();
        let ten_json: Value = serde_json::from_str(ten_body).unwrap();
        assert_eq!(ten_json["tenant_count"], 1);
        let row = &ten_json["tenants"][0];
        assert_eq!(row["tenant"], "acme-finops");
        let cost = row["estimated_cost_usd_today"].as_f64().unwrap();
        let saved = row["estimated_savings_usd_today"].as_f64().unwrap();
        assert!(cost > 0.0, "expected positive cost, got {cost}");
        assert!(saved > 0.0, "expected positive cache savings on turn 2, got {saved}");
        assert_eq!(ten_json["total_estimated_cost_usd_today"].as_f64(), Some(cost));
        assert_eq!(ten_json["total_estimated_savings_usd_today"].as_f64(), Some(saved));

        // Verify Prometheus exposes per-tenant and total USD gauges
        let prom = http_request(addr, "GET /metrics/prometheus HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(prom.contains("ctxir_proxy_total_cost_usd_today "));
        assert!(prom.contains("ctxir_proxy_total_savings_usd_today "));
        assert!(prom.contains("ctxir_proxy_tenant_cost_usd_today{tenant=\"acme-finops\"}"));
        assert!(prom.contains("ctxir_proxy_tenant_savings_usd_today{tenant=\"acme-finops\"}"));

        server.shutdown();

        // Restart brand-new server -> USD cost & savings restored from state_file!
        let mut server2 = ProxyServer::start(cfg).unwrap();
        let addr2 = server2.addr();
        let ten_resp2 = http_request(addr2, "GET /admin/tenants HTTP/1.1\r\nHost: localhost\r\n\r\n");
        let (_, ten_body2) = ten_resp2.split_once("\r\n\r\n").unwrap();
        let ten_json2: Value = serde_json::from_str(ten_body2).unwrap();
        assert_eq!(
            ten_json2["tenants"][0]["estimated_cost_usd_today"].as_f64(),
            Some(cost)
        );
        assert_eq!(
            ten_json2["tenants"][0]["estimated_savings_usd_today"].as_f64(),
            Some(saved)
        );
        server2.shutdown();
        let _ = std::fs::remove_file(&state_path);
    }

    #[test]
    fn rust_proxy_enforces_pricing_profile_and_per_tenant_daily_usd_budget_cap() {
        let (up_addr, _seen) = start_stub_upstream();
        type CapturedBudgetHooks = Arc<Mutex<Vec<String>>>;
        let wh_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let wh_addr = wh_listener.local_addr().unwrap();
        let captured: CapturedBudgetHooks = Arc::new(Mutex::new(Vec::new()));
        let cap_clone = Arc::clone(&captured);
        thread::spawn(move || {
            for stream in wh_listener.incoming().flatten() {
                if let Ok(Some(req)) = read_http_request(&stream, 1024 * 1024) {
                    if let Some((_, ev)) = req
                        .headers
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("x-ctxir-event"))
                    {
                        if let Ok(mut g) = cap_clone.lock() {
                            g.push(ev.clone());
                        }
                    }
                    let mut s = stream;
                    let _ = write_simple_response(&mut s, 200, "OK", "application/json", &[], b"{}");
                }
            }
        });

        let uniq = unix_time_nanos();
        let policy_path = std::env::temp_dir().join(format!("ctxir_budget_policy_{uniq}.json"));
        // Anthropic profile charges $3.75/1M write tokens; a ~300-token prompt costs ~$0.001125.
        // Set starter cap to $0.0015 so 1st request passes and 2nd request triggers HTTP 429 budget_exceeded!
        std::fs::write(
            &policy_path,
            json!({
                "default": { "daily_budget_usd": 0.0015 },
                "tenants": {
                    "whale": { "daily_budget_usd": 100.0 }
                }
            })
            .to_string(),
        )
        .unwrap();

        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            pricing_profile: "anthropic".to_owned(),
            policy_file: Some(policy_path.to_string_lossy().into_owned()),
            webhook_url: Some(format!("http://{wh_addr}/hooks")),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).unwrap();
        let addr = server.addr();

        let health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("\"pricing_profile\":\"anthropic\""));

        let big_text = "Enterprise financial analysis document paragraph with unique data. ".repeat(18);
        let req_for = |tenant: &str, suffix: &str| {
            let body = json!({
                "model": "claude-sonnet-4-5",
                "messages": [{"role": "user", "content": format!("{big_text} {suffix}")}]
            })
            .to_string();
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Tenant: {tenant}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            )
        };

        // 1st starter call succeeds with X-Ctxir-Tenant-Budget-* headers
        let r1 = http_request(addr, &req_for("starter", "call-1"));
        assert!(r1.contains("200 OK"), "got: {r1}");
        assert!(r1.contains("X-Ctxir-Tenant-Budget-Limit-Usd: 0.001500"));

        // 2nd starter call exceeds $0.0015 daily USD cap -> HTTP 429 budget_exceeded!
        let r2 = http_request(addr, &req_for("starter", "call-2"));
        assert!(r2.contains("429 Too Many Requests"), "got: {r2}");
        assert!(r2.contains("tenant daily USD budget exceeded"));
        assert!(r2.contains("X-Ctxir-Tenant-Budget-Limit-Usd: 0.001500"));

        // Whale tenant ($100 cap) succeeds
        let rw = http_request(addr, &req_for("whale", "call-w"));
        assert!(rw.contains("200 OK"), "got: {rw}");

        // Wait for budget_exceeded webhook
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if captured
                .lock()
                .map(|v| v.iter().any(|e| e == "budget_exceeded"))
                .unwrap_or(false)
            {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert!(captured.lock().unwrap().iter().any(|e| e == "budget_exceeded"));

        let prom = http_request(addr, "GET /metrics/prometheus HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(prom.contains("ctxir_proxy_budget_exceeded_requests_total 1"));

        server.shutdown();
        let _ = std::fs::remove_file(&policy_path);
    }

    #[test]
    fn rust_proxy_applies_model_pricing_overrides_and_writes_sanitized_audit_log() {
        let (up_addr, _seen) = start_stub_upstream();
        let uniq = unix_time_nanos();
        let policy_path = std::env::temp_dir().join(format!("ctxir_mp_policy_{uniq}.json"));
        let audit_path = std::env::temp_dir().join(format!("ctxir_audit_{uniq}.jsonl"));
        std::fs::write(
            &policy_path,
            json!({
                "model_pricing": {
                    "gpt-4o-mini": { "input_per_million_usd": 0.15, "cached_input_per_million_usd": 0.015 },
                    "claude-opus-*": { "input_per_million_usd": 15.0, "cached_input_per_million_usd": 1.5, "cache_write_per_million_usd": 18.75 }
                },
                "default": { "allowed_models": ["gpt-4o-mini", "claude-opus-*"] }
            })
            .to_string(),
        )
        .unwrap();

        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            proxy_api_key: Some("audit-secret-33".to_owned()),
            policy_file: Some(policy_path.to_string_lossy().into_owned()),
            audit_log_path: Some(audit_path.to_string_lossy().into_owned()),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).unwrap();
        let addr = server.addr();

        let health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(health.contains("\"audit_log_enabled\":true"));

        // 1. Call cheap model vs frontier wildcard model with identical prompt -> frontier costs ~100x+ more!
        let prompt = "Super secret customer PII text that must NEVER appear in audit logs. ".repeat(10);
        let send = |model: &str, tag: &str| {
            let body = json!({
                "model": model,
                "messages": [{"role": "user", "content": format!("{tag} {prompt}")}]
            })
            .to_string();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: audit-secret-33\r\nX-Ctxir-Tenant: finops\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            http_request(addr, &req)
        };
        let r_mini = send("gpt-4o-mini", "call-mini");
        let r_opus = send("claude-opus-4-5", "call-opus");
        let r_denied = send("forbidden-model", "call-deny");
        assert!(r_mini.contains("200 OK"));
        assert!(r_opus.contains("200 OK"));
        assert!(r_denied.contains("403 Forbidden"));

        let extract_cost = |resp: &str| -> f64 {
            resp.lines()
                .find(|l| l.to_ascii_lowercase().starts_with("x-ctxir-est-cost-usd:"))
                .and_then(|l| l.split_once(':'))
                .and_then(|(_, v)| v.trim().parse::<f64>().ok())
                .unwrap_or(0.0)
        };
        let mini_cost = extract_cost(&r_mini);
        let opus_cost = extract_cost(&r_opus);
        assert!(mini_cost > 0.0);
        assert!(
            opus_cost > mini_cost * 50.0,
            "expected opus ({opus_cost}) >> mini ({mini_cost})"
        );

        // 2. GET /admin/policy exposes model_pricing
        let pol = http_request(
            addr,
            "GET /admin/policy HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: audit-secret-33\r\n\r\n",
        );
        assert!(pol.contains("\"model_pricing\""));
        assert!(pol.contains("\"claude-opus-*\""));

        // 3. Verify sanitized JSONL audit log has 3 events and ZERO prompt text or API key leakage!
        let prom = http_request(addr, "GET /metrics/prometheus HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(prom.contains("ctxir_proxy_audit_events_written_total 3"));

        server.shutdown();

        let audit_raw = std::fs::read_to_string(&audit_path).unwrap();
        assert!(!audit_raw.contains("Super secret customer PII"));
        assert!(!audit_raw.contains("audit-secret-33"));
        let lines: Vec<Value> = audit_raw
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        let evs: Vec<&str> = lines.iter().map(|v| v["event"].as_str().unwrap()).collect();
        assert_eq!(evs, vec!["allowed", "allowed", "policy_denied"]);
        assert_eq!(lines[1]["model"], "claude-opus-4-5");
        assert!(lines[1]["estimated_cost_usd"].as_f64().unwrap() > mini_cost * 50.0);

        let _ = std::fs::remove_file(&policy_path);
        let _ = std::fs::remove_file(&audit_path);
    }

    #[test]
    fn rust_proxy_concurrent_budget_cap_and_live_reload_race_safety() {
        let (up_addr, _seen) = start_stub_upstream();
        let nonce = unix_time_nanos();
        let policy_path = std::env::temp_dir().join(format!("ctxir_chaos_pol_{nonce}.json"));
        let audit_path = std::env::temp_dir().join(format!("ctxir_chaos_audit_{nonce}.jsonl"));
        // Each ~250-token uncached call at $10/M costs ~$0.0025; cap at $0.008 allows <=3 calls!
        let cap_usd = 0.008;
        std::fs::write(
            &policy_path,
            json!({
                "model_pricing": {
                    "stress-model": {
                        "input_per_million_usd": 10.0,
                        "cached_input_per_million_usd": 10.0
                    }
                },
                "tenants": {
                    "race-tenant": {
                        "daily_budget_usd": cap_usd
                    }
                }
            })
            .to_string(),
        )
        .unwrap();

        let cfg = ProxyConfig {
            host: "127.0.0.1".to_owned(),
            port: 0,
            upstream_base_url: format!("http://{up_addr}"),
            proxy_api_key: Some("chaos-key".to_owned()),
            policy_file: Some(policy_path.to_string_lossy().into_owned()),
            audit_log_path: Some(audit_path.to_string_lossy().into_owned()),
            ..ProxyConfig::default()
        };
        let mut server = ProxyServer::start(cfg).expect("start chaos proxy");
        let addr = server.addr();

        let mut handles = Vec::new();
        for i in 0..16usize {
            handles.push(thread::spawn(move || {
                let unique_prompt = format!("unique-race-turn-{i} {}", "secret-pii-marker ".repeat(60));
                let body = json!({
                    "model": "stress-model",
                    "messages": [{"role": "user", "content": unique_prompt}]
                })
                .to_string();
                let req = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: chaos-key\r\nX-Ctxir-Tenant: race-tenant\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                );
                http_request(addr, &req)
            }));
        }
        for _ in 0..2 {
            handles.push(thread::spawn(move || {
                http_request(
                    addr,
                    "POST /admin/policy/reload HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: chaos-key\r\nContent-Length: 2\r\n\r\n{}",
                )
            }));
        }

        let mut ok_count = 0usize;
        let mut budget_429_count = 0usize;
        let mut reload_ok = 0usize;
        for h in handles {
            let resp = h.join().expect("thread must not panic");
            if resp.contains("\"reloaded\":true") {
                reload_ok += 1;
            } else if resp.contains("200 OK") {
                ok_count += 1;
            } else if resp.contains("429 Too Many Requests") {
                budget_429_count += 1;
            } else {
                panic!("unexpected chaos response: {resp}");
            }
        }
        assert_eq!(reload_ok, 2);
        assert_eq!(ok_count + budget_429_count, 16);
        assert!(ok_count >= 1 && budget_429_count >= 1);

        // Verify atomic budget invariant: total recorded spend NEVER exceeds cap_usd!
        let tenants_raw = http_request(
            addr,
            "GET /admin/tenants HTTP/1.1\r\nHost: localhost\r\nX-Ctxir-Api-Key: chaos-key\r\n\r\n",
        );
        let body_json = tenants_raw.split("\r\n\r\n").nth(1).unwrap();
        let parsed: Value = serde_json::from_str(body_json).unwrap();
        let spent = parsed["tenants"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["tenant"] == "race-tenant")
            .unwrap()["estimated_cost_usd_today"]
            .as_f64()
            .unwrap();
        assert!(
            spent <= cap_usd + 1e-9,
            "ATOMIC BUDGET RACE DETECTED: spent {spent} > cap {cap_usd}"
        );

        server.shutdown();
        let audit_raw = std::fs::read_to_string(&audit_path).unwrap();
        assert!(!audit_raw.contains("secret-pii-marker"));
        assert!(!audit_raw.contains("chaos-key"));
        assert!(audit_raw.lines().count() >= 18);

        let _ = std::fs::remove_file(&policy_path);
        let _ = std::fs::remove_file(&audit_path);
    }
}
