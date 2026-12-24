use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use ctxir_core::{
    compare_workloads, lint_sequence, BpeTokenizer, CompileOptions, ContextFrame,
    PrefixCacheSimulator, PricingModel, Provider, TokenizerProfile, ToolDef,
};
use serde_json::{json, Map, Value};

fn usage() -> &'static str {
    "ctxir — Prefix-Cache-Safe Context IR CLI

USAGE:
  ctxir lint <frame_or_trace.json> [--fail-on-error] [--json]
  ctxir diff <left.json> <right.json> [--json]
  ctxir sim <trace.json> [--baseline <naive.json>] [--pricing vllm|anthropic|openai] [--capacity <tokens>] [--json]
  ctxir compile <frame.json> --provider openai|openai_responses|anthropic|gemini|bedrock_converse|vllm --model <name> [--max-tokens <n>] [--headers]
  ctxir tokens <frame.json> [--profile bytes_div4|openai_cl100k|anthropic_claude|gemini_sentencepiece|llama3_bpe] [--tiktoken <vocab.tiktoken>] [--per-block-overhead <n>] [--json]
  ctxir mcp pin|check <tools.json> --lock <ctxir-mcp.lock.json> [--name <server>] [--fail-on-drift] [--json]
"
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<ExitCode, String> {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print!("{}", usage());
        return Ok(ExitCode::SUCCESS);
    }

    match args[0].as_str() {
        "lint" => cmd_lint(&args[1..]),
        "diff" => cmd_diff(&args[1..]),
        "sim" => cmd_sim(&args[1..]),
        "compile" => cmd_compile(&args[1..]),
        "tokens" => cmd_tokens(&args[1..]),
        "mcp" => cmd_mcp(&args[1..]),
        other => Err(format!("unknown subcommand `{other}`\n\n{}", usage())),
    }
}

fn load_frame(path: &str) -> Result<ContextFrame, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    ContextFrame::from_json(&raw).map_err(|e| format!("invalid frame JSON in `{path}`: {e}"))
}

fn load_trace(path: &str) -> Result<Vec<ContextFrame>, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    let frames: Vec<ContextFrame> = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid trace JSON array in `{path}`: {e}"))?;
    for (idx, frame) in frames.iter().enumerate() {
        frame
            .validate()
            .map_err(|e| format!("invalid frame at index {idx} in `{path}`: {e}"))?;
    }
    Ok(frames)
}

fn cmd_lint(args: &[String]) -> Result<ExitCode, String> {
    let path = args
        .first()
        .ok_or_else(|| "lint requires <frame_or_trace.json>".to_owned())?;
    let fail_on_error = args.iter().any(|a| a == "--fail-on-error");
    let as_json = args.iter().any(|a| a == "--json");

    let raw = fs::read_to_string(path).map_err(|e| format!("failed to read `{path}`: {e}"))?;
    let trimmed = raw.trim_start();

    if trimmed.starts_with('[') {
        let frames = load_trace(path)?;
        let refs: Vec<&ContextFrame> = frames.iter().collect();
        let report = lint_sequence(&refs);
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "Sequence lint ({} frames, {} transitions): avg_hit={:.1}%, wasted_tokens={}, findings={}",
                frames.len(),
                report.transitions_checked,
                report.average_prefix_hit_ratio * 100.0,
                report.wasted_prefill_tokens,
                report.findings.len()
            );
            for f in &report.findings {
                println!(
                    "  [{}] {}: {} (suggestion: {})",
                    f.severity.as_str(),
                    f.code.as_str(),
                    f.message,
                    f.suggestion
                );
            }
        }
        if fail_on_error && report.has_errors() {
            return Ok(ExitCode::from(2));
        }
    } else {
        let frame = load_frame(path)?;
        let report = frame.lint();
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "Frame lint ({} blocks, {} est. tokens): findings={}, has_errors={}",
                frame.len(),
                frame.estimated_tokens(),
                report.findings.len(),
                report.has_errors()
            );
            for f in &report.findings {
                println!(
                    "  [{}] {}: {} (suggestion: {})",
                    f.severity.as_str(),
                    f.code.as_str(),
                    f.message,
                    f.suggestion
                );
            }
        }
        if fail_on_error && report.has_errors() {
            return Ok(ExitCode::from(2));
        }
    }

    Ok(ExitCode::SUCCESS)
}

fn cmd_diff(args: &[String]) -> Result<ExitCode, String> {
    if args.len() < 2 {
        return Err("diff requires <left.json> <right.json>".to_owned());
    }
    let left = load_frame(&args[0])?;
    let right = load_frame(&args[1])?;
    let as_json = args.iter().any(|a| a == "--json");

    let cmp = left.compare_prefix(&right);
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&cmp).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Prefix match: {}/{} blocks, {}/{} tokens ({:.1}% hit ratio)",
            cmp.matched_blocks,
            cmp.total_right_blocks,
            cmp.matched_tokens,
            cmp.total_right_tokens,
            cmp.prefix_hit_ratio * 100.0
        );
        if let Some(div) = &cmp.first_divergence {
            println!(
                "First divergence at index {}: {:?} (left={:?}, right={:?})",
                div.index, div.reason, div.left_block_id, div.right_block_id
            );
        } else {
            println!("First divergence: none (100% identical prefix)");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_sim(args: &[String]) -> Result<ExitCode, String> {
    let trace_path = args
        .first()
        .ok_or_else(|| "sim requires <trace.json>".to_owned())?;
    let baseline_path = flag_value(args, "--baseline");
    let pricing_name = flag_value(args, "--pricing").unwrap_or("vllm");
    let capacity: usize = match flag_value(args, "--capacity") {
        Some(v) => v
            .parse()
            .map_err(|_| format!("invalid --capacity value `{v}`"))?,
        None => 500_000,
    };
    let as_json = args.iter().any(|a| a == "--json");

    let pricing = match pricing_name {
        "vllm" => PricingModel::vllm_cluster(),
        "anthropic" => PricingModel::anthropic_like(),
        "openai" => PricingModel::openai_like(),
        other => {
            return Err(format!(
                "invalid --pricing `{other}`; expected vllm, anthropic, or openai"
            ))
        }
    };

    let frames = load_trace(trace_path)?;
    let refs: Vec<&ContextFrame> = frames.iter().collect();

    if let Some(base_path) = baseline_path {
        let base_frames = load_trace(base_path)?;
        let base_refs: Vec<&ContextFrame> = base_frames.iter().collect();
        let cmp = compare_workloads(&base_refs, &refs, capacity, pricing);
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&cmp).map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "Workload comparison ({} calls, pricing={}):",
                cmp.optimized.total_requests, pricing_name
            );
            println!(
                "  Hit ratio      : {:.1}% -> {:.1}% ({:+.1}%)",
                cmp.baseline.overall_hit_ratio * 100.0,
                cmp.optimized.overall_hit_ratio * 100.0,
                cmp.hit_ratio_delta * 100.0
            );
            println!("  Prefill saved  : {} tokens", cmp.prefill_tokens_saved);
            println!(
                "  Cost           : ${:.5} -> ${:.5} ({:.1}% reduction)",
                cmp.baseline.total_actual_cost_usd,
                cmp.optimized.total_actual_cost_usd,
                cmp.cost_reduction_pct
            );
        }
    } else {
        let mut sim = PrefixCacheSimulator::new(capacity, pricing);
        let summary = sim.eval_batch(&refs);
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
            );
        } else {
            println!(
                "Simulation ({} requests, pricing={}): hit_ratio={:.1}%, cached={}/{} tok, cost=${:.5} (saved ${:.5}, {:.1}%)",
                summary.total_requests,
                pricing_name,
                summary.overall_hit_ratio * 100.0,
                summary.total_cached_tokens,
                summary.total_tokens,
                summary.total_actual_cost_usd,
                summary.total_saved_usd,
                summary.cost_reduction_pct
            );
        }
    }

    Ok(ExitCode::SUCCESS)
}

fn cmd_compile(args: &[String]) -> Result<ExitCode, String> {
    let frame_path = args
        .first()
        .ok_or_else(|| "compile requires <frame.json>".to_owned())?;
    let provider_str = flag_value(args, "--provider")
        .ok_or_else(|| "compile requires --provider openai|anthropic|gemini|vllm".to_owned())?;
    let model = flag_value(args, "--model")
        .ok_or_else(|| "compile requires --model <name>".to_owned())?;
    let max_tokens: Option<usize> = match flag_value(args, "--max-tokens") {
        Some(v) => Some(
            v.parse()
                .map_err(|_| format!("invalid --max-tokens value `{v}`"))?,
        ),
        None => None,
    };
    let with_headers = args.iter().any(|a| a == "--headers");

    let provider = match provider_str {
        "openai" => Provider::OpenAi,
        "openai_responses" => Provider::OpenAiResponses,
        "anthropic" => Provider::Anthropic,
        "gemini" => Provider::Gemini,
        "bedrock_converse" => Provider::BedrockConverse,
        "vllm" => Provider::Vllm,
        other => {
            return Err(format!(
                "invalid --provider `{other}`; expected openai, openai_responses, anthropic, gemini, bedrock_converse, or vllm"
            ))
        }
    };

    let frame = load_frame(frame_path)?;
    let mut opts = CompileOptions::new(model);
    if let Some(mt) = max_tokens {
        opts = opts.with_max_tokens(mt);
    }
    let compiled = frame.compile(provider, &opts);
    if with_headers {
        println!(
            "{}",
            serde_json::to_string_pretty(&compiled).map_err(|e| e.to_string())?
        );
    } else {
        println!("{}", compiled.payload_json());
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_tokens(args: &[String]) -> Result<ExitCode, String> {
    let frame_path = args
        .first()
        .ok_or_else(|| "tokens requires <frame.json>".to_owned())?;
    let tiktoken_path = flag_value(args, "--tiktoken");
    let per_block_overhead: usize = match flag_value(args, "--per-block-overhead") {
        Some(v) => v
            .parse()
            .map_err(|_| format!("invalid --per-block-overhead value `{v}`"))?,
        None => 4,
    };
    let profile_name = flag_value(args, "--profile").unwrap_or("openai_cl100k");
    let as_json = args.iter().any(|a| a == "--json");

    let frame = load_frame(frame_path)?;
    let rep = if let Some(vocab_path) = tiktoken_path {
        let bpe = BpeTokenizer::from_tiktoken_file(vocab_path, vocab_path)
            .map_err(|e| e.to_string())?
            .with_per_block_overhead(per_block_overhead);
        bpe.count_frame_report(&frame)
    } else {
        let profile = match profile_name {
            "bytes_div4" => TokenizerProfile::BytesDiv4,
            "openai_cl100k" => TokenizerProfile::OpenAiCl100k,
            "anthropic_claude" => TokenizerProfile::AnthropicClaude,
            "gemini_sentencepiece" => TokenizerProfile::GeminiSentencePiece,
            "llama3_bpe" => TokenizerProfile::Llama3Bpe,
            other => {
                return Err(format!(
                    "invalid --profile `{other}`; expected bytes_div4, openai_cl100k, anthropic_claude, gemini_sentencepiece, or llama3_bpe"
                ))
            }
        };
        frame.count_tokens(&profile)
    };
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "Token count (profile={}): {} total tokens",
            rep.profile, rep.total_tokens
        );
        for (id, count) in &rep.block_tokens {
            println!("  {id:<24} {count:>8}");
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| pair[1].as_str())
}

fn canonicalize_json_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted: BTreeMap<&str, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.as_str(), canonicalize_json_value(v));
            }
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k.to_owned(), v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json_value).collect()),
        other => other.clone(),
    }
}

fn extract_raw_mcp_tools(raw: &Value) -> Result<&[Value], String> {
    if let Some(arr) = raw.as_array() {
        return Ok(arr.as_slice());
    }
    if let Some(obj) = raw.as_object() {
        if let Some(arr) = obj
            .get("result")
            .and_then(|r| r.as_object())
            .and_then(|r| r.get("tools"))
            .and_then(|t| t.as_array())
        {
            return Ok(arr.as_slice());
        }
        if let Some(arr) = obj.get("tools").and_then(|t| t.as_array()) {
            return Ok(arr.as_slice());
        }
    }
    Err("expected a list of tools, {\"tools\": [...]}, or MCP JSON-RPC tools/list payload".to_owned())
}

fn canonicalize_mcp_snapshot(raw: &Value, server_name: &str) -> Result<Value, String> {
    let entries = extract_raw_mcp_tools(raw)?;
    let mut by_name: BTreeMap<String, (Value, ToolDef)> = BTreeMap::new();
    for item in entries {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let (name, desc, raw_schema) = if obj.get("type").and_then(|v| v.as_str()) == Some("function")
            && obj.get("function").is_some_and(|v| v.is_object())
        {
            let fn_obj = obj["function"].as_object().expect("checked object");
            let n = fn_obj
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "function tool missing string `name`".to_owned())?;
            let d = fn_obj
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let s = fn_obj
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            (n.to_owned(), d.to_owned(), s)
        } else {
            let n = obj
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "tool entry missing string `name`".to_owned())?;
            let d = obj
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let s = obj
                .get("inputSchema")
                .or_else(|| obj.get("input_schema"))
                .or_else(|| obj.get("parameters"))
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            (n.to_owned(), d.to_owned(), s)
        };

        let canon_schema = canonicalize_json_value(&raw_schema);
        let tdef = ToolDef::new(&name, &desc, canon_schema.clone()).map_err(|e| e.to_string())?;
        let canon_tool = canonicalize_json_value(&json!({
            "name": name,
            "description": desc,
            "inputSchema": canon_schema,
        }));
        by_name.insert(name, (canon_tool, tdef));
    }

    let mut canon_tools: Vec<Value> = Vec::with_capacity(by_name.len());
    let mut tool_defs: Vec<ToolDef> = Vec::with_capacity(by_name.len());
    for (_, (ct, td)) in by_name {
        canon_tools.push(ct);
        tool_defs.push(td);
    }

    let fingerprint = if tool_defs.is_empty() {
        "empty".to_owned()
    } else {
        let frame = ContextFrame::new()
            .with_tool_set(format!("mcp:{server_name}"), tool_defs)
            .map_err(|e| e.to_string())?;
        frame
            .stable_prefix_hash()
            .or_else(|| frame.root_prefix_hash())
            .unwrap_or_default()
    };

    Ok(canonicalize_json_value(&json!({
        "server_name": server_name,
        "fingerprint_blake3": fingerprint,
        "tool_count": canon_tools.len(),
        "tools": canon_tools,
    })))
}

fn cmd_mcp(args: &[String]) -> Result<ExitCode, String> {
    let action = args
        .first()
        .map(String::as_str)
        .ok_or_else(|| "mcp requires action `pin` or `check`".to_owned())?;
    if !matches!(action, "pin" | "check") {
        return Err(format!("unknown mcp action `{action}`; expected `pin` or `check`"));
    }
    let tools_path = args
        .get(1)
        .ok_or_else(|| format!("mcp {action} requires <tools.json>"))?;
    let lock_path = flag_value(args, "--lock")
        .ok_or_else(|| format!("mcp {action} requires --lock <ctxir-mcp.lock.json>"))?;
    let server_name = flag_value(args, "--name").unwrap_or("default");
    let fail_on_drift = args.iter().any(|a| a == "--fail-on-drift");
    let as_json = args.iter().any(|a| a == "--json");

    let raw_str =
        fs::read_to_string(tools_path).map_err(|e| format!("failed to read `{tools_path}`: {e}"))?;
    let raw_val: Value =
        serde_json::from_str(&raw_str).map_err(|e| format!("invalid JSON in `{tools_path}`: {e}"))?;
    let snap = canonicalize_mcp_snapshot(&raw_val, server_name)?;

    if action == "pin" {
        let mut servers: BTreeMap<String, Value> = BTreeMap::new();
        if Path::new(lock_path).is_file() {
            let existing = fs::read_to_string(lock_path)
                .map_err(|e| format!("failed to read `{lock_path}`: {e}"))?;
            let parsed: Value = serde_json::from_str(&existing)
                .map_err(|e| format!("invalid lockfile JSON in `{lock_path}`: {e}"))?;
            if let Some(map) = parsed.get("servers").and_then(|v| v.as_object()) {
                for (k, v) in map {
                    servers.insert(k.clone(), v.clone());
                }
            }
        }
        servers.insert(server_name.to_owned(), snap.clone());
        let mut srv_map = Map::new();
        for (k, v) in servers {
            srv_map.insert(k, v);
        }
        let lock_obj = canonicalize_json_value(&json!({
            "schema_version": 1,
            "servers": Value::Object(srv_map),
        }));
        if let Some(parent) = Path::new(lock_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("failed to create dir: {e}"))?;
            }
        }
        let serialized = format!(
            "{}\n",
            serde_json::to_string_pretty(&lock_obj).map_err(|e| e.to_string())?
        );
        fs::write(lock_path, serialized)
            .map_err(|e| format!("failed to write `{lock_path}`: {e}"))?;
        if as_json {
            println!(
                "{}",
                serde_json::to_string_pretty(&snap).map_err(|e| e.to_string())?
            );
        } else {
            let fp = snap["fingerprint_blake3"].as_str().unwrap_or("");
            let short_fp = &fp[..fp.len().min(16)];
            println!(
                "Pinned MCP server `{server_name}` ({} tools, blake3={short_fp}) -> {lock_path}",
                snap["tool_count"].as_u64().unwrap_or(0)
            );
        }
        return Ok(ExitCode::SUCCESS);
    }

    let lock_raw =
        fs::read_to_string(lock_path).map_err(|e| format!("failed to read `{lock_path}`: {e}"))?;
    let lock_val: Value = serde_json::from_str(&lock_raw)
        .map_err(|e| format!("invalid lockfile JSON in `{lock_path}`: {e}"))?;
    let pinned_opt = lock_val
        .get("servers")
        .and_then(|v| v.as_object())
        .and_then(|m| m.get(server_name));

    let cand_fp = snap["fingerprint_blake3"].as_str().unwrap_or("").to_owned();
    let cand_tools = snap["tools"].as_array().cloned().unwrap_or_default();

    let (pinned_fp, added, removed, modified, drifted) = match pinned_opt {
        None => {
            let added_names: Vec<String> = cand_tools
                .iter()
                .filter_map(|t| t.get("name").and_then(|v| v.as_str()).map(str::to_owned))
                .collect();
            (String::new(), added_names, Vec::new(), Vec::new(), true)
        }
        Some(pinned) => {
            let p_fp = pinned
                .get("fingerprint_blake3")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let mut p_map: BTreeMap<String, String> = BTreeMap::new();
            if let Some(arr) = pinned.get("tools").and_then(|v| v.as_array()) {
                for t in arr {
                    if let Some(n) = t.get("name").and_then(|v| v.as_str()) {
                        let canon = serde_json::to_string(&canonicalize_json_value(t))
                            .unwrap_or_default();
                        p_map.insert(n.to_owned(), canon);
                    }
                }
            }
            let mut c_map: BTreeMap<String, String> = BTreeMap::new();
            for t in &cand_tools {
                if let Some(n) = t.get("name").and_then(|v| v.as_str()) {
                    let canon =
                        serde_json::to_string(&canonicalize_json_value(t)).unwrap_or_default();
                    c_map.insert(n.to_owned(), canon);
                }
            }
            let p_keys: BTreeSet<&String> = p_map.keys().collect();
            let c_keys: BTreeSet<&String> = c_map.keys().collect();
            let added: Vec<String> = c_keys.difference(&p_keys).map(|s| (*s).clone()).collect();
            let removed: Vec<String> = p_keys.difference(&c_keys).map(|s| (*s).clone()).collect();
            let modified: Vec<String> = p_keys
                .intersection(&c_keys)
                .filter(|k| p_map[**k] != c_map[**k])
                .map(|s| (*s).clone())
                .collect();
            let is_drifted =
                !added.is_empty() || !removed.is_empty() || !modified.is_empty() || p_fp != cand_fp;
            (p_fp, added, removed, modified, is_drifted)
        }
    };

    let report = canonicalize_json_value(&json!({
        "server_name": server_name,
        "drifted": drifted,
        "cache_busting": drifted,
        "pinned_fingerprint": pinned_fp,
        "candidate_fingerprint": cand_fp,
        "added_tools": added,
        "removed_tools": removed,
        "modified_tools": modified,
    }));

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        let status = if drifted { "DRIFT" } else { "CLEAN" };
        println!(
            "ctxir-mcp {status} (`{server_name}`): added={}, removed={}, modified={}",
            added.len(),
            removed.len(),
            modified.len()
        );
    }

    if fail_on_drift && drifted {
        Ok(ExitCode::from(1))
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_canonicalize_produces_identical_blake3_across_shuffled_schemas() {
        let left = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "result": {
                "tools": [
                    {
                        "name": "z_tool",
                        "description": "Z",
                        "inputSchema": {
                            "properties": {"b": {"type": "integer"}, "a": {"type": "string"}},
                            "type": "object"
                        }
                    },
                    {
                        "name": "a_tool",
                        "description": "A",
                        "inputSchema": {"type": "object", "properties": {}}
                    }
                ]
            }
        });
        let right = json!({
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "a_tool",
                        "description": "A",
                        "parameters": {"properties": {}, "type": "object"}
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "z_tool",
                        "description": "Z",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}
                        }
                    }
                }
            ]
        });

        let s1 = canonicalize_mcp_snapshot(&left, "demo").unwrap();
        let s2 = canonicalize_mcp_snapshot(&right, "demo").unwrap();
        assert_eq!(s1["fingerprint_blake3"], s2["fingerprint_blake3"]);
        assert_eq!(s1["tools"], s2["tools"]);
        assert_eq!(s1["tool_count"], 2);
    }
}
