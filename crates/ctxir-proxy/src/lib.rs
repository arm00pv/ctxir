//! Standalone zero-dependency native Rust HTTP reverse-proxy sidecar (`ctxir-proxy`).
//!
//! Built purely on `std::net::TcpListener` / `TcpStream` + `ctxir-core` + `serde_json`
//! (zero external HTTP crate dependencies, ~5 MB RAM footprint, sub-millisecond overhead).
//! Auto-heals `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`, streams SSE
//! responses incrementally, and exposes `/health`, `/metrics`, and `/metrics/prometheus`.

use std::collections::{BTreeMap, HashSet};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use ctxir_core::{
    line_is_volatile, rank_replicas_hrw, CompileOptions, ContextFrame, PrefixCacheSimulator,
    PricingModel, Provider, Role, Stratum, ToolDef,
};
use serde_json::{json, Map, Value};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const DASHBOARD_HTML: &str = include_str!("dashboard.html");
const DASHBOARD_CSP: &str = "default-src 'self' 'unsafe-inline'; connect-src 'self' https://api.github.com; frame-ancestors 'none'";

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
        }
    }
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
    sim_hit_sum: f64,
    sim_hit_count: u64,
    unique_prefixes: HashSet<String>,
    protocol_counts: BTreeMap<String, u64>,
    replica_counts: BTreeMap<String, u64>,
    replica_health: BTreeMap<String, bool>,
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
        json!({
            "requests_total": self.requests_total,
            "healed_requests": self.healed_requests,
            "passthrough_requests": self.passthrough_requests,
            "error_requests": self.error_requests,
            "volatile_lines_extracted": self.volatile_lines_extracted,
            "failover_events": self.failover_events,
            "avg_simulated_cache_hit_ratio": self.avg_sim_hit_ratio(),
            "unique_stable_prefixes": self.unique_prefixes.len(),
            "requests_by_protocol": self.protocol_counts,
            "requests_by_replica": self.replica_counts,
            "replica_health": self.replica_health,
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
            "# HELP ctxir_proxy_avg_simulated_cache_hit_ratio Rolling average simulated KV-cache prefix hit ratio (0.0-1.0).".to_owned(),
            "# TYPE ctxir_proxy_avg_simulated_cache_hit_ratio gauge".to_owned(),
            format!("ctxir_proxy_avg_simulated_cache_hit_ratio {}", self.avg_sim_hit_ratio()),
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
        lines.push(String::new());
        lines.join("\n")
    }
}

#[derive(Debug, Clone)]
pub struct HealOutcome {
    pub protocol: &'static str,
    pub body: Value,
    pub extra_upstream_headers: Vec<(String, String)>,
    pub extracted_volatile_lines: Vec<String>,
    pub extracted_volatile_count: usize,
    pub affinity_key: Option<String>,
    pub stable_prefix_hash: Option<String>,
    pub simulated_cache_hit_ratio: f64,
}

pub fn detect_route_protocol(path: &str) -> Option<&'static str> {
    let clean = path.split('?').next().unwrap_or(path).trim_end_matches('/');
    if clean.ends_with("/chat/completions") {
        Some("openai")
    } else if clean.ends_with("/responses") {
        Some("openai_responses")
    } else if clean.ends_with("/messages") {
        Some("anthropic")
    } else {
        None
    }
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
    let mut out = Vec::new();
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
            out.push(t);
        }
    }
    out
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
            frame = frame
                .with_turn(
                    format!("turn-{turn_idx}"),
                    parsed_role,
                    text,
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

/// Auto-heal a JSON request body for `/v1/chat/completions`, `/v1/responses`, or `/v1/messages`.
pub fn heal_proxy_payload(
    path: &str,
    body: &Value,
    simulator: &mut PrefixCacheSimulator,
    config: &ProxyConfig,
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
    let (provider, max_tokens) = match protocol {
        "openai" => {
            let Some(arr) = obj.get("messages").and_then(|v| v.as_array()) else {
                return Ok(None);
            };
            norm_msgs.extend(arr.iter().cloned());
            let mt = obj.get("max_tokens").and_then(|v| v.as_u64()).map(|n| n as usize);
            (Provider::OpenAi, mt)
        }
        "openai_responses" => {
            if !obj.contains_key("input") && !obj.contains_key("instructions") {
                return Ok(None);
            }
            if let Some(inst) = obj.get("instructions").and_then(|v| v.as_str()) {
                if !inst.is_empty() {
                    norm_msgs.push(json!({"role": "system", "content": inst}));
                }
            }
            if let Some(inp) = obj.get("input") {
                match inp {
                    Value::String(s) => norm_msgs.push(json!({"role": "user", "content": s})),
                    Value::Array(items) => {
                        for item in items {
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
            if let Some(sys) = obj.get("system") {
                let sys_text = extract_content_text(sys);
                if !sys_text.is_empty() {
                    norm_msgs.push(json!({"role": "system", "content": sys_text}));
                }
            }
            norm_msgs.extend(arr.iter().cloned());
            let mt = obj.get("max_tokens").and_then(|v| v.as_u64()).map(|n| n as usize);
            (Provider::Anthropic, mt)
        }
        _ => return Ok(None),
    };

    let (frame, extracted) =
        build_frame_from_messages(&norm_msgs, tools, config.extract_volatile_ephemerals)?;

    if config.strict_lint {
        let lint = frame.lint();
        if lint.has_errors() {
            let codes: Vec<&str> = lint.findings.iter().map(|f| f.code.as_str()).collect();
            return Err(format!("strict_lint blocked proxy dispatch: {codes:?}"));
        }
    }

    let sim_res = simulator.eval_request(&frame);
    let mut opts = CompileOptions::new(model);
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
        "openai" => {
            if let Some(m) = compiled.payload.get("messages") {
                out.insert("messages".to_owned(), m.clone());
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
        "openai_responses" => {
            if let Some(i) = compiled.payload.get("input") {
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
            if let Some(m) = compiled.payload.get("messages") {
                out.insert("messages".to_owned(), m.clone());
            }
            if let Some(s) = compiled.payload.get("system") {
                out.insert("system".to_owned(), s.clone());
            }
            if let Some(t) = compiled.payload.get("tools") {
                out.insert("tools".to_owned(), t.clone());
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
        body: Value::Object(out),
        extra_upstream_headers,
        extracted_volatile_lines: extracted,
        extracted_volatile_count: extracted_count,
        affinity_key,
        stable_prefix_hash: frame.stable_prefix_hash(),
        simulated_cache_hit_ratio: sim_res.cache_hit_ratio,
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
    )
}

#[derive(Debug, Clone)]
struct ParsedUpstream {
    raw_url: String,
    host_header: String,
    connect_addr: String,
    base_path: String,
}

fn parse_http_upstream(base_url: &str) -> Result<ParsedUpstream, String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    let rest = if let Some(r) = trimmed.strip_prefix("http://") {
        r
    } else if trimmed.starts_with("https://") {
        return Err(
            "ctxir-proxy native binary forwards plaintext HTTP upstreams (e.g. vLLM/Ollama/SGLang/Envoy); use `ctxir proxy` (Python) for direct HTTPS upstreams".to_owned(),
        );
    } else {
        trimmed
    };

    let (authority, base_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
        None => (rest, String::new()),
    };

    let connect_addr = if authority.contains(':') {
        authority.to_owned()
    } else {
        format!("{authority}:80")
    };

    Ok(ParsedUpstream {
        raw_url: trimmed.to_owned(),
        host_header: authority.to_owned(),
        connect_addr,
        base_path,
    })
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

struct SharedState {
    config: ProxyConfig,
    upstreams: Vec<ParsedUpstream>,
    simulator: Mutex<PrefixCacheSimulator>,
    metrics: Mutex<ProxyMetrics>,
}

fn probe_upstream_once(replica: &ParsedUpstream, health_path: &str) -> bool {
    let probe_timeout = Duration::from_millis(500);
    let mut addrs = match replica.connect_addr.to_socket_addrs() {
        Ok(it) => it,
        Err(_) => return false,
    };
    let Some(sock_addr) = addrs.next() else {
        return false;
    };
    let mut stream = match TcpStream::connect_timeout(&sock_addr, probe_timeout) {
        Ok(s) => s,
        Err(_) => return false,
    };
    if health_path.is_empty() {
        return true;
    }
    let timeout = Duration::from_secs(2);
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let path = join_upstream_path(&replica.base_path, health_path);
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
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

fn write_simple_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    extra_headers: &[(String, String)],
    body: &[u8],
) -> io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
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

struct ParsedHttpRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn read_http_request(
    stream: &TcpStream,
    max_body_bytes: usize,
) -> Result<Option<ParsedHttpRequest>, (u16, String)> {
    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    match reader.read_line(&mut req_line) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(e) => return Err((400, format!("failed reading request line: {e}"))),
    }

    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err((400, "malformed HTTP request line".to_owned()));
    }
    let method = parts[0].to_owned();
    let path = parts[1].to_owned();

    let mut headers = Vec::new();
    let mut header_bytes = req_line.len();
    let mut content_length: usize = 0;
    let mut is_chunked = false;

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
            }
            headers.push((key, val));
        }
    }

    if content_length > max_body_bytes {
        return Err((413, "request body exceeds max_body_bytes limit".to_owned()));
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

    Ok(Some(ParsedHttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn handle_connection(mut client: TcpStream, state: Arc<SharedState>) {
    let timeout = Duration::from_secs(state.config.timeout_secs);
    let _ = client.set_read_timeout(Some(timeout));
    let _ = client.set_write_timeout(Some(timeout));

    let ParsedHttpRequest {
        method,
        path,
        headers,
        body: raw_body,
    } = match read_http_request(&client, state.config.max_body_bytes) {
            Ok(Some(req)) => req,
            Ok(None) => return,
            Err((code, msg)) => {
                if let Ok(mut m) = state.metrics.lock() {
                    m.record_error();
                }
                let err_json = json!({"error": msg}).to_string();
                let _ = write_simple_response(
                    &mut client,
                    code,
                    "Bad Request",
                    "application/json",
                    &[],
                    err_json.as_bytes(),
                );
                return;
            }
        };

    let clean_path = path.split('?').next().unwrap_or(&path);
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
                    "stable_prefix_hash": outcome.stable_prefix_hash,
                    "extra_upstream_headers": extra_map,
                    "healed_payload": outcome.body,
                })
                .to_string();
                let _ = write_simple_response(
                    &mut client,
                    200,
                    "OK",
                    "application/json",
                    &[],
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
            "upstream": state.config.upstream_base_url,
            "upstreams": replicas,
            "replica_health": health_map,
        })
        .to_string();
        let _ = write_simple_response(
            &mut client,
            200,
            "OK",
            "application/json",
            &[],
            body.as_bytes(),
        );
        return;
    }

    if method == "GET" && clean_path == "/metrics" {
        let body = state
            .metrics
            .lock()
            .map(|m| m.snapshot_json().to_string())
            .unwrap_or_else(|_| "{}".to_owned());
        let _ = write_simple_response(
            &mut client,
            200,
            "OK",
            "application/json",
            &[],
            body.as_bytes(),
        );
        return;
    }

    if method == "GET" && clean_path == "/metrics/prometheus" {
        let body = state
            .metrics
            .lock()
            .map(|m| m.to_prometheus())
            .unwrap_or_default();
        let _ = write_simple_response(
            &mut client,
            200,
            "OK",
            "text/plain; version=0.0.4; charset=utf-8",
            &[],
            body.as_bytes(),
        );
        return;
    }

    let mut forward_headers: Vec<(String, String)> = headers
        .into_iter()
        .filter(|(k, _)| !is_hop_by_hop(k))
        .collect();
    let mut outgoing_body = raw_body;
    let mut ctxir_resp_headers: Vec<(String, String)> = Vec::new();
    let mut is_stream = false;
    let mut healed_meta: Option<(&'static str, usize, f64, Option<String>)> = None;
    let mut affinity_key: Option<String> = None;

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
            heal_proxy_payload(&path, &parsed, &mut sim, &state.config)
        };

        match heal_res {
            Ok(Some(outcome)) => {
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
                ctxir_resp_headers.push((
                    "X-Ctxir-Sim-Cache-Hit".to_owned(),
                    format!("{:.4}", outcome.simulated_cache_hit_ratio),
                ));
                affinity_key = outcome.affinity_key;
                healed_meta = Some((
                    outcome.protocol,
                    outcome.extracted_volatile_count,
                    outcome.simulated_cache_hit_ratio,
                    outcome.stable_prefix_hash,
                ));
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

    // Rank upstream replicas via BLAKE3 Rendezvous Hashing (HRW), placing proactively-healthy
    // replicas first and demoting known-unhealthy replicas to last-resort failover.
    let candidate_order: Vec<&ParsedUpstream> = if state.upstreams.len() > 1 {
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

    let mut connected: Option<(TcpStream, &ParsedUpstream)> = None;
    let mut last_err = String::new();
    for (attempt, replica) in candidate_order.iter().enumerate() {
        match TcpStream::connect(&replica.connect_addr) {
            Ok(s) => {
                if attempt > 0 {
                    if let Ok(mut m) = state.metrics.lock() {
                        m.record_failover();
                    }
                }
                connected = Some((s, replica));
                break;
            }
            Err(e) => {
                last_err = format!("{} ({e})", replica.raw_url);
            }
        }
    }

    let (mut upstream, chosen_replica) = match connected {
        Some(pair) => pair,
        None => {
            if let Ok(mut m) = state.metrics.lock() {
                m.record_error();
            }
            let err_json = json!({"error": format!("upstream connect error: {last_err}")}).to_string();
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

    ctxir_resp_headers.push((
        "X-Ctxir-Target-Replica".to_owned(),
        chosen_replica.raw_url.clone(),
    ));
    if let Some((proto, extracted_cnt, sim_hit, sp_hash)) = healed_meta {
        if let Ok(mut m) = state.metrics.lock() {
            m.record_healed(
                proto,
                &path,
                &chosen_replica.raw_url,
                extracted_cnt,
                sim_hit,
                sp_hash,
            );
        }
    }

    let _ = upstream.set_read_timeout(Some(timeout));
    let _ = upstream.set_write_timeout(Some(timeout));

    let upstream_path = join_upstream_path(&chosen_replica.base_path, &path);
    let mut req_head = format!(
        "{method} {upstream_path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
        chosen_replica.host_header
    );
    if !outgoing_body.is_empty() || matches!(method.as_str(), "POST" | "PUT" | "PATCH") {
        req_head.push_str(&format!("Content-Length: {}\r\n", outgoing_body.len()));
    }
    for (k, v) in &forward_headers {
        req_head.push_str(&format!("{k}: {v}\r\n"));
    }
    req_head.push_str("\r\n");

    if upstream.write_all(req_head.as_bytes()).is_err()
        || (!outgoing_body.is_empty() && upstream.write_all(&outgoing_body).is_err())
        || upstream.flush().is_err()
    {
        if let Ok(mut m) = state.metrics.lock() {
            m.record_error();
        }
        let err_json = json!({"error": "upstream write failed"}).to_string();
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

    let mut up_reader = BufReader::new(upstream);
    let mut status_line = String::new();
    if up_reader.read_line(&mut status_line).unwrap_or(0) == 0 {
        if let Ok(mut m) = state.metrics.lock() {
            m.record_error();
        }
        let err_json = json!({"error": "empty upstream response"}).to_string();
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

    let mut up_headers: Vec<(String, String)> = Vec::new();
    let mut resp_is_sse = is_stream;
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
            if key.eq_ignore_ascii_case("content-type")
                && val.to_ascii_lowercase().contains("text/event-stream")
            {
                resp_is_sse = true;
            }
            if !is_hop_by_hop(&key) {
                up_headers.push((key, val));
            }
        }
    }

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
        let mut line_buf = Vec::new();
        loop {
            line_buf.clear();
            match up_reader.read_until(b'\n', &mut line_buf) {
                Ok(0) => break,
                Ok(_) => {
                    if client.write_all(&line_buf).is_err() || client.flush().is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    } else {
        let mut resp_body = Vec::new();
        let _ = up_reader.read_to_end(&mut resp_body);
        let mut resp_head = format!("{}\r\n", status_line.trim_end_matches(&['\r', '\n'][..]));
        for (k, v) in &up_headers {
            resp_head.push_str(&format!("{k}: {v}\r\n"));
        }
        for (k, v) in &ctxir_resp_headers {
            resp_head.push_str(&format!("{k}: {v}\r\n"));
        }
        resp_head.push_str(&format!(
            "Content-Length: {}\r\nConnection: close\r\n\r\n",
            resp_body.len()
        ));
        let _ = client.write_all(resp_head.as_bytes());
        let _ = client.write_all(&resp_body);
        let _ = client.flush();
    }
}

pub struct ProxyServer {
    addr: SocketAddr,
    stop_flag: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
    probe_handle: Option<thread::JoinHandle<()>>,
}

impl ProxyServer {
    pub fn start(config: ProxyConfig) -> Result<Self, String> {
        let raw_upstreams = config.effective_upstreams();
        let mut upstreams = Vec::with_capacity(raw_upstreams.len());
        for raw in &raw_upstreams {
            upstreams.push(parse_http_upstream(raw)?);
        }
        let bind_addr = format!("{}:{}", config.host, config.port);
        let listener = TcpListener::bind(&bind_addr)
            .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
        let addr = listener.local_addr().map_err(|e| e.to_string())?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to configure listener: {e}"))?;

        let simulator =
            PrefixCacheSimulator::new(config.kv_capacity_tokens, PricingModel::vllm_cluster());
        let mut metrics = ProxyMetrics::default();
        let canonical_urls: Vec<String> = upstreams.iter().map(|u| u.raw_url.clone()).collect();
        metrics.init_replicas(&canonical_urls);
        let probe_interval_ms = config.health_check_interval_ms;
        let state = Arc::new(SharedState {
            config,
            upstreams,
            simulator: Mutex::new(simulator),
            metrics: Mutex::new(metrics),
        });
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);

        let probe_handle = if probe_interval_ms > 0 {
            let probe_state = Arc::clone(&state);
            let probe_stop = Arc::clone(&stop_flag);
            Some(thread::spawn(move || {
                while !probe_stop.load(Ordering::Relaxed) {
                    for replica in &probe_state.upstreams {
                        let ok = probe_upstream_once(replica, &probe_state.config.health_check_path);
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
            handle: Some(handle),
            probe_handle,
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
}
