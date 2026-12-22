use std::fs;
use std::process::ExitCode;

use ctxir_core::{
    compare_workloads, lint_sequence, BpeTokenizer, CompileOptions, ContextFrame,
    PrefixCacheSimulator, PricingModel, Provider, TokenizerProfile,
};

fn usage() -> &'static str {
    "ctxir — Prefix-Cache-Safe Context IR CLI

USAGE:
  ctxir lint <frame_or_trace.json> [--fail-on-error] [--json]
  ctxir diff <left.json> <right.json> [--json]
  ctxir sim <trace.json> [--baseline <naive.json>] [--pricing vllm|anthropic|openai] [--capacity <tokens>] [--json]
  ctxir compile <frame.json> --provider openai|openai_responses|anthropic|gemini|bedrock_converse|vllm --model <name> [--max-tokens <n>] [--headers]
  ctxir tokens <frame.json> [--profile bytes_div4|openai_cl100k|anthropic_claude|gemini_sentencepiece|llama3_bpe] [--tiktoken <vocab.tiktoken>] [--per-block-overhead <n>] [--json]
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
