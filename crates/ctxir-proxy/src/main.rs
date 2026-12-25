use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use ctxir_proxy::{parse_otlp_headers, ProxyConfig, ProxyServer};

fn usage() -> &'static str {
    "ctxir-proxy — Native Rust HTTP/HTTPS (rustls) Prefix-Cache Reverse-Proxy Sidecar

USAGE:
  ctxir-proxy [--host <ip>] [--port <port>] [--upstream <http(s)://host[:port]>]
              [--upstreams <url1,url2,...>] [--health-interval <secs>]
              [--health-path <path>] [--ca-cert <pem-path>]
              [--otlp-endpoint <http(s)://collector:4318/v1/traces>]
              [--otlp-service-name <name>] [--otlp-headers <k=v,k2=v2>]
              [--rate-limit-rpm <n>] [--rate-limit-burst <n>]
              [--proxy-api-key <key>] [--tenant-daily-tokens <n>]
              [--tenant-daily-budget-usd <usd>] [--pricing-profile vllm|openai|anthropic]
              [--cors-origin <origin>] [--policy-file <json-path>]
              [--policy-watch-interval <secs>] [--state-file <json-path>]
              [--audit-log <jsonl-path>]
              [--webhook-url <http(s)://...>] [--webhook-secret <secret>]
              [--anthropic-ttl 5m|1h] [--strict-lint] [--no-extract-volatile]
              [--no-auto-diff-heal] [--compact-tool-chars <n>]
              [--compact-above-tokens <n>] [--prefix-affinity-queue]
              [--fallback-upstream <url>] [--spillover-above-tokens <n>]
              [--fallback-model <model>]
              [--inject-stream-usage] [--debug-requests]

ENVIRONMENT VARIABLES:
  CTXIR_HOST, CTXIR_PORT, CTXIR_UPSTREAM, CTXIR_UPSTREAMS,
  CTXIR_HEALTH_INTERVAL_S, CTXIR_HEALTH_PATH, CTXIR_CA_CERT,
  CTXIR_OTLP_ENDPOINT, CTXIR_OTLP_SERVICE_NAME, CTXIR_OTLP_HEADERS,
  CTXIR_RATE_LIMIT_RPM, CTXIR_RATE_LIMIT_BURST,
  CTXIR_PROXY_API_KEY, CTXIR_TENANT_DAILY_TOKENS, CTXIR_TENANT_DAILY_BUDGET_USD,
  CTXIR_PRICING_PROFILE, CTXIR_CORS_ORIGIN,
  CTXIR_POLICY_FILE, CTXIR_POLICY_WATCH_INTERVAL_S, CTXIR_STATE_FILE,
  CTXIR_AUDIT_LOG, CTXIR_WEBHOOK_URL, CTXIR_WEBHOOK_SECRET,
  CTXIR_ANTHROPIC_TTL, CTXIR_STRICT_LINT, CTXIR_NO_EXTRACT_VOLATILE,
  CTXIR_NO_AUTO_DIFF_HEAL, CTXIR_COMPACT_TOOL_CHARS,
  CTXIR_COMPACT_ABOVE_TOKENS, CTXIR_PREFIX_AFFINITY_QUEUE,
  CTXIR_FALLBACK_UPSTREAM, CTXIR_SPILLOVER_ABOVE_TOKENS, CTXIR_FALLBACK_MODEL,
  CTXIR_INJECT_STREAM_USAGE, CTXIR_DEBUG_REQUESTS

ENDPOINTS:
  POST /v1/chat/completions   OpenAI / DeepSeek / Ollama / vLLM auto-healing proxy
  POST /api/chat              Native Ollama chat & NDJSON streaming auto-healing proxy
  POST /v1/responses          OpenAI Responses API auto-healing proxy
  POST /v1/messages           Anthropic Messages API auto-healing proxy
  GET  /admin/policy          Authenticated active tenant policy introspection
  GET  /admin/tenants         Authenticated per-tenant quota & tier status
  POST /admin/policy/reload   Authenticated zero-downtime policy hot-reload
  GET  /ui                    Built-in live Web UI & prefix-heal playground
  GET  /openapi.json          OpenAPI 3.1.0 machine-readable API contract
  GET  /health                JSON liveness/readiness check
  GET  /metrics               JSON live metrics snapshot
  GET  /metrics/prometheus    Prometheus 0.0.4 exposition metrics
"
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| matches!(a.as_str(), "-h" | "--help" | "help")) {
        print!("{}", usage());
        return ExitCode::SUCCESS;
    }

    let mut cfg = ProxyConfig::from_env();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.host = v.clone();
                } else {
                    eprintln!("error: --host requires a value");
                    return ExitCode::FAILURE;
                }
            }
            "--port" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<u16>().ok()) {
                    Some(p) => cfg.port = p,
                    None => {
                        eprintln!("error: --port requires a valid 0..65535 integer");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--upstream" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.upstream_base_url = v.clone();
                } else {
                    eprintln!("error: --upstream requires a value");
                    return ExitCode::FAILURE;
                }
            }
            "--upstreams" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    let parsed: Vec<String> = v
                        .split(',')
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if parsed.is_empty() {
                        eprintln!("error: --upstreams requires at least one URL");
                        return ExitCode::FAILURE;
                    }
                    cfg.upstream_base_url = parsed[0].clone();
                    cfg.upstream_base_urls = parsed;
                } else {
                    eprintln!("error: --upstreams requires a comma-separated URL list");
                    return ExitCode::FAILURE;
                }
            }
            "--anthropic-ttl" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.anthropic_cache_ttl = Some(v.clone());
                } else {
                    eprintln!("error: --anthropic-ttl requires 5m or 1h");
                    return ExitCode::FAILURE;
                }
            }
            "--health-interval" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<f64>().ok()) {
                    Some(secs) if secs >= 0.0 => {
                        cfg.health_check_interval_ms = (secs * 1000.0).round() as u64;
                    }
                    _ => {
                        eprintln!("error: --health-interval requires a non-negative number of seconds");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--health-path" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.health_check_path = v.clone();
                } else {
                    eprintln!("error: --health-path requires a path string");
                    return ExitCode::FAILURE;
                }
            }
            "--ca-cert" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.ca_cert_path = Some(v.clone());
                } else {
                    eprintln!("error: --ca-cert requires a PEM file path");
                    return ExitCode::FAILURE;
                }
            }
            "--otlp-endpoint" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.otlp_endpoint = Some(v.clone());
                } else {
                    eprintln!("error: --otlp-endpoint requires an OTLP HTTP(S) URL");
                    return ExitCode::FAILURE;
                }
            }
            "--otlp-service-name" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.otlp_service_name = v.clone();
                } else {
                    eprintln!("error: --otlp-service-name requires a service name");
                    return ExitCode::FAILURE;
                }
            }
            "--otlp-headers" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    cfg.otlp_headers = parse_otlp_headers(v);
                } else {
                    eprintln!("error: --otlp-headers requires comma-separated Key=Value pairs");
                    return ExitCode::FAILURE;
                }
            }
            "--rate-limit-rpm" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<u32>().ok()) {
                    Some(n) => cfg.rate_limit_rpm = n,
                    None => {
                        eprintln!("error: --rate-limit-rpm requires a non-negative integer");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--rate-limit-burst" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<u32>().ok()) {
                    Some(n) => cfg.rate_limit_burst = n,
                    None => {
                        eprintln!("error: --rate-limit-burst requires a non-negative integer");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--proxy-api-key" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if !v.is_empty() {
                        cfg.proxy_api_key = Some(v.clone());
                    }
                } else {
                    eprintln!("error: --proxy-api-key requires a non-empty secret key");
                    return ExitCode::FAILURE;
                }
            }
            "--tenant-daily-tokens" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<u64>().ok()) {
                    Some(n) => cfg.tenant_daily_tokens = n,
                    None => {
                        eprintln!("error: --tenant-daily-tokens requires a non-negative integer");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--tenant-daily-budget-usd" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<f64>().ok()) {
                    Some(f) if f.is_finite() && f >= 0.0 => cfg.tenant_daily_budget_usd = f,
                    _ => {
                        eprintln!(
                            "error: --tenant-daily-budget-usd requires a non-negative number"
                        );
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--pricing-profile" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if !v.is_empty() {
                        cfg.pricing_profile = v.clone();
                    }
                } else {
                    eprintln!("error: --pricing-profile requires vllm, openai, or anthropic");
                    return ExitCode::FAILURE;
                }
            }
            "--cors-origin" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if !v.is_empty() {
                        cfg.cors_allow_origin = Some(v.clone());
                    }
                } else {
                    eprintln!("error: --cors-origin requires an allowed origin string");
                    return ExitCode::FAILURE;
                }
            }
            "--policy-file" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if !v.is_empty() {
                        cfg.policy_file = Some(v.clone());
                    }
                } else {
                    eprintln!("error: --policy-file requires a JSON file path");
                    return ExitCode::FAILURE;
                }
            }
            "--policy-watch-interval" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<f64>().ok()) {
                    Some(secs) if secs >= 0.0 => {
                        cfg.policy_watch_interval_ms = (secs * 1000.0).round() as u64;
                    }
                    _ => {
                        eprintln!(
                            "error: --policy-watch-interval requires a non-negative number of seconds"
                        );
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--state-file" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if !v.is_empty() {
                        cfg.state_file = Some(v.clone());
                    }
                } else {
                    eprintln!("error: --state-file requires a JSON file path");
                    return ExitCode::FAILURE;
                }
            }
            "--audit-log" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if !v.is_empty() {
                        cfg.audit_log_path = Some(v.clone());
                    }
                } else {
                    eprintln!("error: --audit-log requires a JSONL file path");
                    return ExitCode::FAILURE;
                }
            }
            "--webhook-url" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if !v.is_empty() {
                        cfg.webhook_url = Some(v.clone());
                    }
                } else {
                    eprintln!("error: --webhook-url requires an HTTP(S) URL");
                    return ExitCode::FAILURE;
                }
            }
            "--webhook-secret" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if !v.is_empty() {
                        cfg.webhook_secret = Some(v.clone());
                    }
                } else {
                    eprintln!("error: --webhook-secret requires a non-empty signing secret");
                    return ExitCode::FAILURE;
                }
            }
            "--strict-lint" => cfg.strict_lint = true,
            "--no-extract-volatile" => cfg.extract_volatile_ephemerals = false,
            "--no-auto-diff-heal" => cfg.auto_diff_heal = false,
            "--compact-tool-chars" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) => cfg.compact_tool_chars = n,
                    None => {
                        eprintln!("error: --compact-tool-chars requires a non-negative integer");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--compact-above-tokens" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) => cfg.compact_above_tokens = n,
                    None => {
                        eprintln!("error: --compact-above-tokens requires a non-negative integer");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--prefix-affinity-queue" => cfg.prefix_affinity_queue = true,
            "--fallback-upstream" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if !v.is_empty() {
                        cfg.fallback_upstream = Some(v.clone());
                    }
                } else {
                    eprintln!("error: --fallback-upstream requires an HTTP(S) URL");
                    return ExitCode::FAILURE;
                }
            }
            "--spillover-above-tokens" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) => cfg.spillover_above_tokens = n,
                    None => {
                        eprintln!("error: --spillover-above-tokens requires a non-negative integer");
                        return ExitCode::FAILURE;
                    }
                }
            }
            "--fallback-model" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if !v.is_empty() {
                        cfg.fallback_model = Some(v.clone());
                    }
                } else {
                    eprintln!("error: --fallback-model requires a model name");
                    return ExitCode::FAILURE;
                }
            }
            "--inject-stream-usage" => cfg.inject_stream_usage = true,
            "--debug-requests" => cfg.debug_requests = true,
            other => {
                eprintln!("error: unknown argument `{other}`\n\n{}", usage());
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    match ProxyServer::start(cfg.clone()) {
        Ok(server) => {
            println!(
                "ctxir-proxy (rust-native {}) listening on {} -> upstream {} (ui: {}/ui, health: {}/health, prometheus: {}/metrics/prometheus)",
                env!("CARGO_PKG_VERSION"),
                server.base_url(),
                cfg.upstream_base_url,
                server.base_url(),
                server.base_url(),
                server.base_url(),
            );
            loop {
                thread::sleep(Duration::from_secs(60));
            }
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
