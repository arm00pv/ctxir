use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::block::{BlockPayload, ContextBlock, MediaKind, Provenance, Role, Stratum, ToolDef};
use crate::canonical::to_canonical_json_string;
use crate::context::ContextFrame;
use crate::mcp::canonicalize_json_value;

/// Target LLM inference provider / wire protocol for [`compile_frame`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    /// OpenAI Chat Completions API (`/v1/chat/completions`) with automatic `prompt_cache_key`.
    OpenAi,
    /// OpenAI Responses API (`/v1/responses`) with `instructions`, `input`, and `prompt_cache_key`.
    OpenAiResponses,
    /// Anthropic Messages API (`/v1/messages`) with explicit `cache_control` breakpoints.
    Anthropic,
    /// Google Gemini `generateContent` API (`systemInstruction`, `functionDeclarations`, `contents`).
    Gemini,
    /// AWS Bedrock Converse API (`/model/{modelId}/converse`) with native `cachePoint` breakpoints.
    BedrockConverse,
    /// Self-hosted vLLM / SGLang / `llm-d` / Ollama / DeepSeek / OpenRouter OpenAI-compatible API.
    Vllm,
}

impl Provider {
    pub fn as_str(self) -> &'static str {
        match self {
            Provider::OpenAi => "openai",
            Provider::OpenAiResponses => "openai_responses",
            Provider::Anthropic => "anthropic",
            Provider::Gemini => "gemini",
            Provider::BedrockConverse => "bedrock_converse",
            Provider::Vllm => "vllm",
        }
    }
}

/// Configuration for compiling a [`ContextFrame`] into a provider-native wire payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompileOptions {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Explicit cache routing key. When `None` and `auto_cache_key` is `true`, derived
    /// deterministically from `frame.stable_prefix_hash()`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    /// Automatically populate provider cache-key / affinity routing headers from `stable_prefix_hash()`.
    pub auto_cache_key: bool,
    /// Maximum explicit `cache_control` breakpoints emitted for Anthropic (API limit is 4).
    pub max_anthropic_breakpoints: usize,
    /// Optional extended TTL for Anthropic `cache_control` (e.g. `"1h"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anthropic_cache_ttl: Option<String>,
    /// Prefix formatted `MemorySlice` blocks with deterministic provenance metadata
    /// (`source_id`, `version`, `scope` — intentionally omitting mutable `ttl_secs`).
    pub include_memory_provenance_header: bool,
}

impl CompileOptions {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            max_tokens: None,
            temperature: None,
            prompt_cache_key: None,
            auto_cache_key: true,
            max_anthropic_breakpoints: 4,
            anthropic_cache_ttl: None,
            include_memory_provenance_header: true,
        }
    }

    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = Some(temperature);
        self
    }

    pub fn with_prompt_cache_key(mut self, key: impl Into<String>) -> Self {
        self.prompt_cache_key = Some(key.into());
        self
    }

    pub fn with_auto_cache_key(mut self, enabled: bool) -> Self {
        self.auto_cache_key = enabled;
        self
    }

    pub fn with_max_anthropic_breakpoints(mut self, limit: usize) -> Self {
        self.max_anthropic_breakpoints = limit;
        self
    }

    pub fn with_anthropic_cache_ttl(mut self, ttl: impl Into<String>) -> Self {
        self.anthropic_cache_ttl = Some(ttl.into());
        self
    }

    pub fn with_memory_provenance_header(mut self, include: bool) -> Self {
        self.include_memory_provenance_header = include;
        self
    }
}

/// Wire-ready provider payload and prefix-cache routing headers produced by [`compile_frame`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledRequest {
    pub provider: Provider,
    pub model: String,
    pub payload: Value,
    pub headers: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stable_prefix_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_prefix_hash: Option<String>,
    pub cache_breakpoints_placed: usize,
    pub estimated_tokens: usize,
    pub warnings: Vec<String>,
}

impl CompiledRequest {
    /// Deterministic canonical JSON string of [`CompiledRequest::payload`].
    pub fn payload_json(&self) -> String {
        to_canonical_json_string(&self.payload)
    }
}

/// Compile a [`ContextFrame`] into a deterministic, prefix-cache-safe request for `provider`.
pub fn compile_frame(
    frame: &ContextFrame,
    provider: Provider,
    options: &CompileOptions,
) -> CompiledRequest {
    match provider {
        Provider::OpenAi => compile_openai_compatible(frame, Provider::OpenAi, options),
        Provider::OpenAiResponses => compile_openai_responses(frame, options),
        Provider::Vllm => compile_openai_compatible(frame, Provider::Vllm, options),
        Provider::Anthropic => compile_anthropic(frame, options),
        Provider::Gemini => compile_gemini(frame, options),
        Provider::BedrockConverse => compile_bedrock_converse(frame, options),
    }
}

fn compile_openai_compatible(
    frame: &ContextFrame,
    provider: Provider,
    options: &CompileOptions,
) -> CompiledRequest {
    let ordered = frame.ordered_blocks();
    let stable_hash = frame.stable_prefix_hash();
    let root_hash = frame.root_prefix_hash();
    let breakpoint_hash = frame.last_breakpoint_hash();
    let mut warnings = Vec::new();

    let mut messages: Vec<Value> = Vec::new();
    let mut all_tools: Vec<&ToolDef> = Vec::new();

    for block in &ordered {
        match (&block.stratum, &block.payload) {
            (Stratum::PinnedPrefix, BlockPayload::Text { text }) => {
                messages.push(json!({
                    "role": "system",
                    "content": text,
                }));
            }
            (Stratum::ToolSet, BlockPayload::Tools { tools }) => {
                all_tools.extend(tools.iter());
            }
            (
                Stratum::MemorySlice,
                BlockPayload::Memory {
                    content,
                    provenance,
                },
            ) => {
                let formatted = format_memory_slice(
                    &block.id,
                    content,
                    provenance.as_ref(),
                    options.include_memory_provenance_header,
                );
                messages.push(json!({
                    "role": "system",
                    "content": formatted,
                }));
            }
            (
                Stratum::Turn,
                BlockPayload::Message {
                    role,
                    content,
                    tool_call_id,
                    name,
                },
            ) => {
                let mut msg = Map::new();
                msg.insert("role".to_owned(), Value::String(role.as_str().to_owned()));
                msg.insert("content".to_owned(), Value::String(content.clone()));
                if let Some(tcid) = tool_call_id {
                    msg.insert("tool_call_id".to_owned(), Value::String(tcid.clone()));
                }
                if let Some(n) = name {
                    msg.insert("name".to_owned(), Value::String(n.clone()));
                }
                messages.push(Value::Object(msg));
            }
            (Stratum::Ephemeral, BlockPayload::Text { text }) => {
                messages.push(json!({
                    "role": "user",
                    "content": format!("[ephemeral id={}]\n{}", block.id, text),
                }));
            }
            (
                _,
                BlockPayload::Media {
                    media_kind,
                    mime_type,
                    uri,
                    caption,
                    ..
                },
            ) => {
                let mut parts: Vec<Value> = Vec::new();
                if let Some(cap) = caption {
                    parts.push(json!({"type": "text", "text": cap}));
                }
                match media_kind {
                    MediaKind::Image => {
                        parts.push(json!({
                            "type": "image_url",
                            "image_url": { "url": uri },
                        }));
                    }
                    MediaKind::Audio => {
                        parts.push(json!({
                            "type": "input_audio",
                            "input_audio": {
                                "data": strip_data_uri_prefix(uri),
                                "format": audio_format_from_mime(mime_type),
                            }
                        }));
                    }
                }
                messages.push(json!({
                    "role": "user",
                    "content": parts,
                }));
            }
            _ => {
                warnings.push(format!(
                    "skipped unexpected payload variant for block `{}` in stratum `{}`",
                    block.id,
                    block.stratum.as_str()
                ));
            }
        }
    }

    all_tools.sort_by(|a, b| a.name.cmp(&b.name));
    let compiled_tools: Vec<Value> = all_tools
        .into_iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": canonicalize_json_value(&t.input_schema),
                }
            })
        })
        .collect();

    let cache_key = resolve_cache_key(options, stable_hash.as_deref());

    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(options.model.clone()));
    body.insert("messages".to_owned(), Value::Array(messages));
    if !compiled_tools.is_empty() {
        body.insert("tools".to_owned(), Value::Array(compiled_tools));
    }
    if let Some(max_tok) = options.max_tokens {
        body.insert("max_tokens".to_owned(), json!(max_tok));
    }
    if let Some(temp) = options.temperature {
        body.insert("temperature".to_owned(), json!(temp));
    }
    if provider == Provider::OpenAi {
        if let Some(ref key) = cache_key {
            body.insert("prompt_cache_key".to_owned(), Value::String(key.clone()));
        }
    } else if let Some(ref explicit_key) = options.prompt_cache_key {
        // On vLLM, only attach prompt_cache_key in body when explicitly requested.
        body.insert(
            "prompt_cache_key".to_owned(),
            Value::String(explicit_key.clone()),
        );
    }

    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    if let Some(ref sh) = stable_hash {
        headers.insert("x-ctxir-stable-prefix-hash".to_owned(), sh.clone());
    }
    if provider == Provider::Vllm {
        if let Some(ref bh) = breakpoint_hash {
            headers.insert("x-ctxir-breakpoint-hash".to_owned(), bh.clone());
        }
        if let Some(ref key) = cache_key {
            headers.insert("x-request-affinity-key".to_owned(), key.clone());
        }
    }

    CompiledRequest {
        provider,
        model: options.model.clone(),
        payload: canonicalize_json_value(&Value::Object(body)),
        headers,
        stable_prefix_hash: stable_hash,
        root_prefix_hash: root_hash,
        cache_breakpoints_placed: 0,
        estimated_tokens: frame.estimated_tokens(),
        warnings,
    }
}

fn compile_anthropic(frame: &ContextFrame, options: &CompileOptions) -> CompiledRequest {
    let ordered = frame.ordered_blocks();
    let stable_hash = frame.stable_prefix_hash();
    let root_hash = frame.root_prefix_hash();
    let mut warnings = Vec::new();

    let mut remaining_breakpoints = options.max_anthropic_breakpoints;
    let mut breakpoints_placed = 0usize;
    let mut dropped_breakpoints = 0usize;

    let mut take_breakpoint = || -> Option<Value> {
        if remaining_breakpoints > 0 {
            remaining_breakpoints -= 1;
            breakpoints_placed += 1;
            let mut cc = Map::new();
            cc.insert("type".to_owned(), Value::String("ephemeral".to_owned()));
            if let Some(ref ttl) = options.anthropic_cache_ttl {
                cc.insert("ttl".to_owned(), Value::String(ttl.clone()));
            }
            Some(Value::Object(cc))
        } else {
            dropped_breakpoints += 1;
            None
        }
    };

    // Anthropic evaluates prefix caching strictly in order: tools -> system -> messages.
    let mut all_tools: Vec<&ToolDef> = Vec::new();
    let mut tools_want_breakpoint = false;
    let mut system_blocks: Vec<Value> = Vec::new();
    let mut messages: Vec<Value> = Vec::new();

    for block in &ordered {
        match (&block.stratum, &block.payload) {
            (Stratum::ToolSet, BlockPayload::Tools { tools }) => {
                all_tools.extend(tools.iter());
                if block.cache_breakpoint {
                    tools_want_breakpoint = true;
                }
            }
            (Stratum::PinnedPrefix, BlockPayload::Text { text }) => {
                let mut sb = Map::new();
                sb.insert("type".to_owned(), Value::String("text".to_owned()));
                sb.insert("text".to_owned(), Value::String(text.clone()));
                if block.cache_breakpoint {
                    if let Some(cc) = take_breakpoint() {
                        sb.insert("cache_control".to_owned(), cc);
                    }
                }
                system_blocks.push(Value::Object(sb));
            }
            (
                Stratum::MemorySlice,
                BlockPayload::Memory {
                    content,
                    provenance,
                },
            ) => {
                let formatted = format_memory_slice(
                    &block.id,
                    content,
                    provenance.as_ref(),
                    options.include_memory_provenance_header,
                );
                let mut sb = Map::new();
                sb.insert("type".to_owned(), Value::String("text".to_owned()));
                sb.insert("text".to_owned(), Value::String(formatted));
                if block.cache_breakpoint {
                    if let Some(cc) = take_breakpoint() {
                        sb.insert("cache_control".to_owned(), cc);
                    }
                }
                system_blocks.push(Value::Object(sb));
            }
            (
                Stratum::Turn,
                BlockPayload::Message {
                    role,
                    content,
                    tool_call_id,
                    ..
                },
            ) => match role {
                Role::System => {
                    warnings.push(format!(
                        "Turn block `{}` uses Role::System; folded into Anthropic `system` array",
                        block.id
                    ));
                    system_blocks.push(json!({
                        "type": "text",
                        "text": content,
                    }));
                }
                Role::User => {
                    let mut part = Map::new();
                    part.insert("type".to_owned(), Value::String("text".to_owned()));
                    part.insert("text".to_owned(), Value::String(content.clone()));
                    if block.cache_breakpoint {
                        if let Some(cc) = take_breakpoint() {
                            part.insert("cache_control".to_owned(), cc);
                        }
                    }
                    push_anthropic_message(&mut messages, "user", Value::Object(part));
                }
                Role::Assistant => {
                    let mut part = Map::new();
                    part.insert("type".to_owned(), Value::String("text".to_owned()));
                    part.insert("text".to_owned(), Value::String(content.clone()));
                    if block.cache_breakpoint {
                        if let Some(cc) = take_breakpoint() {
                            part.insert("cache_control".to_owned(), cc);
                        }
                    }
                    push_anthropic_message(&mut messages, "assistant", Value::Object(part));
                }
                Role::Tool => {
                    let mut part = Map::new();
                    part.insert("type".to_owned(), Value::String("tool_result".to_owned()));
                    part.insert(
                        "tool_use_id".to_owned(),
                        Value::String(
                            tool_call_id
                                .clone()
                                .unwrap_or_else(|| block.id.clone()),
                        ),
                    );
                    part.insert("content".to_owned(), Value::String(content.clone()));
                    if block.cache_breakpoint {
                        if let Some(cc) = take_breakpoint() {
                            part.insert("cache_control".to_owned(), cc);
                        }
                    }
                    push_anthropic_message(&mut messages, "user", Value::Object(part));
                }
            },
            (Stratum::Ephemeral, BlockPayload::Text { text }) => {
                let part = json!({
                    "type": "text",
                    "text": format!("[ephemeral id={}]\n{}", block.id, text),
                });
                push_anthropic_message(&mut messages, "user", part);
            }
            (
                _,
                BlockPayload::Media {
                    media_kind,
                    mime_type,
                    uri,
                    caption,
                    ..
                },
            ) => {
                if let Some(cap) = caption {
                    push_anthropic_message(
                        &mut messages,
                        "user",
                        json!({"type": "text", "text": cap}),
                    );
                }
                if *media_kind == MediaKind::Image {
                    let source = if uri.starts_with("data:") {
                        json!({
                            "type": "base64",
                            "media_type": mime_type,
                            "data": strip_data_uri_prefix(uri),
                        })
                    } else {
                        json!({
                            "type": "url",
                            "url": uri,
                        })
                    };
                    let mut part = Map::new();
                    part.insert("type".to_owned(), Value::String("image".to_owned()));
                    part.insert("source".to_owned(), source);
                    if block.cache_breakpoint {
                        if let Some(cc) = take_breakpoint() {
                            part.insert("cache_control".to_owned(), cc);
                        }
                    }
                    push_anthropic_message(&mut messages, "user", Value::Object(part));
                } else {
                    warnings.push(format!(
                        "Anthropic Messages API does not natively accept audio block `{}`; emitted text placeholder",
                        block.id
                    ));
                    push_anthropic_message(
                        &mut messages,
                        "user",
                        json!({"type": "text", "text": format!("[audio id={} mime={}]", block.id, mime_type)}),
                    );
                }
            }
            _ => {}
        }
    }

    all_tools.sort_by(|a, b| a.name.cmp(&b.name));
    let mut compiled_tools: Vec<Value> = all_tools
        .into_iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "input_schema": canonicalize_json_value(&t.input_schema),
            })
        })
        .collect();

    if tools_want_breakpoint && !compiled_tools.is_empty() {
        if let Some(cc) = take_breakpoint() {
            if let Some(Value::Object(last_tool)) = compiled_tools.last_mut() {
                last_tool.insert("cache_control".to_owned(), cc);
            }
        }
    }

    if dropped_breakpoints > 0 {
        warnings.push(format!(
            "omitted {} excess cache_control breakpoint(s) to stay within Anthropic limit ({})",
            dropped_breakpoints, options.max_anthropic_breakpoints
        ));
    }

    if messages.is_empty() {
        warnings.push(
            "Anthropic Messages API requires at least one message in `messages`".to_owned(),
        );
    }

    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(options.model.clone()));
    body.insert(
        "max_tokens".to_owned(),
        json!(options.max_tokens.unwrap_or(4096)),
    );
    if let Some(temp) = options.temperature {
        body.insert("temperature".to_owned(), json!(temp));
    }
    if !system_blocks.is_empty() {
        body.insert("system".to_owned(), Value::Array(system_blocks));
    }
    if !compiled_tools.is_empty() {
        body.insert("tools".to_owned(), Value::Array(compiled_tools));
    }
    body.insert("messages".to_owned(), Value::Array(messages));

    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    headers.insert("anthropic-version".to_owned(), "2023-06-01".to_owned());
    if options.anthropic_cache_ttl.as_deref() == Some("1h") {
        headers.insert(
            "anthropic-beta".to_owned(),
            "extended-cache-ttl-2025-04-11".to_owned(),
        );
    }
    if let Some(ref sh) = stable_hash {
        headers.insert("x-ctxir-stable-prefix-hash".to_owned(), sh.clone());
    }

    CompiledRequest {
        provider: Provider::Anthropic,
        model: options.model.clone(),
        payload: canonicalize_json_value(&Value::Object(body)),
        headers,
        stable_prefix_hash: stable_hash,
        root_prefix_hash: root_hash,
        cache_breakpoints_placed: breakpoints_placed,
        estimated_tokens: frame.estimated_tokens(),
        warnings,
    }
}

fn compile_gemini(frame: &ContextFrame, options: &CompileOptions) -> CompiledRequest {
    let ordered = frame.ordered_blocks();
    let stable_hash = frame.stable_prefix_hash();
    let root_hash = frame.root_prefix_hash();
    let mut warnings = Vec::new();

    let mut system_parts: Vec<Value> = Vec::new();
    let mut all_tools: Vec<&ToolDef> = Vec::new();
    let mut contents: Vec<Value> = Vec::new();

    for block in &ordered {
        match (&block.stratum, &block.payload) {
            (Stratum::PinnedPrefix, BlockPayload::Text { text }) => {
                system_parts.push(json!({ "text": text }));
            }
            (Stratum::ToolSet, BlockPayload::Tools { tools }) => {
                all_tools.extend(tools.iter());
            }
            (
                Stratum::MemorySlice,
                BlockPayload::Memory {
                    content,
                    provenance,
                },
            ) => {
                let formatted = format_memory_slice(
                    &block.id,
                    content,
                    provenance.as_ref(),
                    options.include_memory_provenance_header,
                );
                system_parts.push(json!({ "text": formatted }));
            }
            (
                Stratum::Turn,
                BlockPayload::Message {
                    role,
                    content,
                    name,
                    ..
                },
            ) => match role {
                Role::System => {
                    warnings.push(format!(
                        "Turn block `{}` uses Role::System; folded into Gemini `systemInstruction`",
                        block.id
                    ));
                    system_parts.push(json!({ "text": content }));
                }
                Role::User => {
                    push_gemini_content(&mut contents, "user", json!({ "text": content }));
                }
                Role::Assistant => {
                    push_gemini_content(&mut contents, "model", json!({ "text": content }));
                }
                Role::Tool => {
                    let fn_name = name.clone().unwrap_or_else(|| block.id.clone());
                    push_gemini_content(
                        &mut contents,
                        "user",
                        json!({
                            "functionResponse": {
                                "name": fn_name,
                                "response": { "content": content }
                            }
                        }),
                    );
                }
            },
            (Stratum::Ephemeral, BlockPayload::Text { text }) => {
                push_gemini_content(
                    &mut contents,
                    "user",
                    json!({ "text": format!("[ephemeral id={}]\n{}", block.id, text) }),
                );
            }
            (
                _,
                BlockPayload::Media {
                    mime_type,
                    uri,
                    caption,
                    ..
                },
            ) => {
                if let Some(cap) = caption {
                    push_gemini_content(&mut contents, "user", json!({ "text": cap }));
                }
                let media_part = if uri.starts_with("data:") {
                    json!({
                        "inlineData": {
                            "mimeType": mime_type,
                            "data": strip_data_uri_prefix(uri),
                        }
                    })
                } else {
                    json!({
                        "fileData": {
                            "mimeType": mime_type,
                            "fileUri": uri,
                        }
                    })
                };
                push_gemini_content(&mut contents, "user", media_part);
            }
            _ => {}
        }
    }

    all_tools.sort_by(|a, b| a.name.cmp(&b.name));
    let fn_decls: Vec<Value> = all_tools
        .into_iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "parameters": canonicalize_json_value(&t.input_schema),
            })
        })
        .collect();

    let mut body = Map::new();
    if !system_parts.is_empty() {
        body.insert(
            "systemInstruction".to_owned(),
            json!({ "parts": system_parts }),
        );
    }
    if !fn_decls.is_empty() {
        body.insert(
            "tools".to_owned(),
            json!([{ "functionDeclarations": fn_decls }]),
        );
    }
    body.insert("contents".to_owned(), Value::Array(contents));

    let mut gen_cfg = Map::new();
    if let Some(max_tok) = options.max_tokens {
        gen_cfg.insert("maxOutputTokens".to_owned(), json!(max_tok));
    }
    if let Some(temp) = options.temperature {
        gen_cfg.insert("temperature".to_owned(), json!(temp));
    }
    if !gen_cfg.is_empty() {
        body.insert("generationConfig".to_owned(), Value::Object(gen_cfg));
    }

    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    if let Some(ref sh) = stable_hash {
        headers.insert("x-ctxir-stable-prefix-hash".to_owned(), sh.clone());
    }
    if let Some(key) = resolve_cache_key(options, stable_hash.as_deref()) {
        headers.insert("x-ctxir-cache-key".to_owned(), key);
    }

    CompiledRequest {
        provider: Provider::Gemini,
        model: options.model.clone(),
        payload: canonicalize_json_value(&Value::Object(body)),
        headers,
        stable_prefix_hash: stable_hash,
        root_prefix_hash: root_hash,
        cache_breakpoints_placed: 0,
        estimated_tokens: frame.estimated_tokens(),
        warnings,
    }
}

fn push_anthropic_message(messages: &mut Vec<Value>, role: &str, content_part: Value) {
    if let Some(Value::Object(last)) = messages.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some(role) {
            if let Some(Value::Array(parts)) = last.get_mut("content") {
                parts.push(content_part);
                return;
            }
        }
    }
    messages.push(json!({
        "role": role,
        "content": [content_part],
    }));
}

fn push_gemini_content(contents: &mut Vec<Value>, role: &str, part: Value) {
    if let Some(Value::Object(last)) = contents.last_mut() {
        if last.get("role").and_then(Value::as_str) == Some(role) {
            if let Some(Value::Array(parts)) = last.get_mut("parts") {
                parts.push(part);
                return;
            }
        }
    }
    contents.push(json!({
        "role": role,
        "parts": [part],
    }));
}

fn format_memory_slice(
    id: &str,
    content: &str,
    provenance: Option<&Provenance>,
    include_header: bool,
) -> String {
    if !include_header {
        return content.to_owned();
    }
    let mut attrs = vec![format!("id={id}")];
    if let Some(p) = provenance {
        attrs.push(format!("source={}", p.source_id));
        if let Some(ref v) = p.version {
            attrs.push(format!("version={v}"));
        }
        if let Some(ref s) = p.scope {
            attrs.push(format!("scope={s}"));
        }
    }
    format!("[memory {}]\n{}", attrs.join(" "), content)
}

fn resolve_cache_key(options: &CompileOptions, stable_hash: Option<&str>) -> Option<String> {
    if let Some(ref explicit) = options.prompt_cache_key {
        return Some(explicit.clone());
    }
    if options.auto_cache_key {
        return stable_hash.map(|h| format!("ctxir:{}", &h[..16.min(h.len())]));
    }
    None
}

fn compile_openai_responses(frame: &ContextFrame, options: &CompileOptions) -> CompiledRequest {
    let ordered = frame.ordered_blocks();
    let stable_hash = frame.stable_prefix_hash();
    let root_hash = frame.root_prefix_hash();
    let mut warnings = Vec::new();

    let mut instruction_parts: Vec<String> = Vec::new();
    let mut all_tools: Vec<&ToolDef> = Vec::new();
    let mut input_items: Vec<Value> = Vec::new();

    for block in &ordered {
        match (&block.stratum, &block.payload) {
            (Stratum::PinnedPrefix, BlockPayload::Text { text }) => {
                instruction_parts.push(text.clone());
            }
            (Stratum::ToolSet, BlockPayload::Tools { tools }) => {
                all_tools.extend(tools.iter());
            }
            (
                Stratum::MemorySlice,
                BlockPayload::Memory {
                    content,
                    provenance,
                },
            ) => {
                instruction_parts.push(format_memory_slice(
                    &block.id,
                    content,
                    provenance.as_ref(),
                    options.include_memory_provenance_header,
                ));
            }
            (
                Stratum::Turn,
                BlockPayload::Message {
                    role,
                    content,
                    tool_call_id,
                    ..
                },
            ) => match role {
                Role::Tool => {
                    input_items.push(json!({
                        "type": "function_call_output",
                        "call_id": tool_call_id.clone().unwrap_or_else(|| block.id.clone()),
                        "output": content,
                    }));
                }
                Role::System => {
                    warnings.push(format!(
                        "Turn block `{}` uses Role::System; folded into Responses API `instructions`",
                        block.id
                    ));
                    instruction_parts.push(content.clone());
                }
                Role::User | Role::Assistant => {
                    input_items.push(json!({
                        "role": role.as_str(),
                        "content": [{ "type": "input_text", "text": content }],
                    }));
                }
            },
            (Stratum::Ephemeral, BlockPayload::Text { text }) => {
                input_items.push(json!({
                    "role": "user",
                    "content": [{
                        "type": "input_text",
                        "text": format!("[ephemeral id={}]\n{}", block.id, text),
                    }],
                }));
            }
            (
                _,
                BlockPayload::Media {
                    media_kind,
                    uri,
                    caption,
                    ..
                },
            ) => {
                let mut content: Vec<Value> = Vec::new();
                if let Some(cap) = caption {
                    content.push(json!({"type": "input_text", "text": cap}));
                }
                if *media_kind == MediaKind::Image {
                    content.push(json!({"type": "input_image", "image_url": uri}));
                } else {
                    content.push(json!({"type": "input_text", "text": format!("[audio uri={uri}]")}));
                }
                input_items.push(json!({"role": "user", "content": content}));
            }
            _ => {}
        }
    }

    all_tools.sort_by(|a, b| a.name.cmp(&b.name));
    let compiled_tools: Vec<Value> = all_tools
        .into_iter()
        .map(|t| {
            json!({
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": canonicalize_json_value(&t.input_schema),
            })
        })
        .collect();

    let cache_key = resolve_cache_key(options, stable_hash.as_deref());
    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(options.model.clone()));
    if !instruction_parts.is_empty() {
        body.insert(
            "instructions".to_owned(),
            Value::String(instruction_parts.join("\n\n")),
        );
    }
    body.insert("input".to_owned(), Value::Array(input_items));
    if !compiled_tools.is_empty() {
        body.insert("tools".to_owned(), Value::Array(compiled_tools));
    }
    if let Some(max_tok) = options.max_tokens {
        body.insert("max_output_tokens".to_owned(), json!(max_tok));
    }
    if let Some(temp) = options.temperature {
        body.insert("temperature".to_owned(), json!(temp));
    }
    if let Some(ref key) = cache_key {
        body.insert("prompt_cache_key".to_owned(), Value::String(key.clone()));
    }

    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    if let Some(ref sh) = stable_hash {
        headers.insert("x-ctxir-stable-prefix-hash".to_owned(), sh.clone());
    }

    CompiledRequest {
        provider: Provider::OpenAiResponses,
        model: options.model.clone(),
        payload: canonicalize_json_value(&Value::Object(body)),
        headers,
        stable_prefix_hash: stable_hash,
        root_prefix_hash: root_hash,
        cache_breakpoints_placed: 0,
        estimated_tokens: frame.estimated_tokens(),
        warnings,
    }
}

fn strip_data_uri_prefix(uri: &str) -> String {
    if let Some(idx) = uri.find(";base64,") {
        uri[idx + 8..].to_owned()
    } else {
        uri.to_owned()
    }
}

fn audio_format_from_mime(mime: &str) -> &'static str {
    let lower = mime.to_ascii_lowercase();
    if lower.contains("mp3") || lower.contains("mpeg") {
        "mp3"
    } else if lower.contains("ogg") {
        "ogg"
    } else if lower.contains("flac") {
        "flac"
    } else {
        "wav"
    }
}

fn image_format_from_mime(mime: &str) -> &'static str {
    let lower = mime.to_ascii_lowercase();
    if lower.contains("jpeg") || lower.contains("jpg") {
        "jpeg"
    } else if lower.contains("gif") {
        "gif"
    } else if lower.contains("webp") {
        "webp"
    } else {
        "png"
    }
}

fn compile_bedrock_converse(frame: &ContextFrame, options: &CompileOptions) -> CompiledRequest {
    let ordered = frame.ordered_blocks();
    let stable_hash = frame.stable_prefix_hash();
    let root_hash = frame.root_prefix_hash();
    let mut warnings = Vec::new();

    let mut system_blocks: Vec<Value> = Vec::new();
    let mut all_tools: Vec<&ToolDef> = Vec::new();
    let mut tools_want_breakpoint = false;
    let mut messages: Vec<Value> = Vec::new();
    let mut breakpoints_placed = 0usize;

    for block in &ordered {
        match (&block.stratum, &block.payload) {
            (Stratum::PinnedPrefix, BlockPayload::Text { text }) => {
                system_blocks.push(json!({ "text": text }));
                if block.cache_breakpoint {
                    system_blocks.push(json!({ "cachePoint": { "type": "default" } }));
                    breakpoints_placed += 1;
                }
            }
            (Stratum::ToolSet, BlockPayload::Tools { tools }) => {
                all_tools.extend(tools.iter());
                if block.cache_breakpoint {
                    tools_want_breakpoint = true;
                }
            }
            (
                Stratum::MemorySlice,
                BlockPayload::Memory {
                    content,
                    provenance,
                },
            ) => {
                let formatted = format_memory_slice(
                    &block.id,
                    content,
                    provenance.as_ref(),
                    options.include_memory_provenance_header,
                );
                system_blocks.push(json!({ "text": formatted }));
                if block.cache_breakpoint {
                    system_blocks.push(json!({ "cachePoint": { "type": "default" } }));
                    breakpoints_placed += 1;
                }
            }
            (
                Stratum::Turn,
                BlockPayload::Message {
                    role,
                    content,
                    tool_call_id,
                    ..
                },
            ) => match role {
                Role::System => {
                    warnings.push(format!(
                        "Turn block `{}` uses Role::System; folded into Bedrock `system` array",
                        block.id
                    ));
                    system_blocks.push(json!({ "text": content }));
                }
                Role::User => {
                    push_anthropic_message(&mut messages, "user", json!({ "text": content }));
                }
                Role::Assistant => {
                    push_anthropic_message(&mut messages, "assistant", json!({ "text": content }));
                }
                Role::Tool => {
                    let part = json!({
                        "toolResult": {
                            "toolUseId": tool_call_id.clone().unwrap_or_else(|| block.id.clone()),
                            "content": [{ "text": content }],
                        }
                    });
                    push_anthropic_message(&mut messages, "user", part);
                }
            },
            (Stratum::Ephemeral, BlockPayload::Text { text }) => {
                push_anthropic_message(
                    &mut messages,
                    "user",
                    json!({ "text": format!("[ephemeral id={}]\n{}", block.id, text) }),
                );
            }
            (
                _,
                BlockPayload::Media {
                    media_kind,
                    mime_type,
                    uri,
                    caption,
                    ..
                },
            ) => {
                if let Some(cap) = caption {
                    push_anthropic_message(&mut messages, "user", json!({ "text": cap }));
                }
                if *media_kind == MediaKind::Image {
                    push_anthropic_message(
                        &mut messages,
                        "user",
                        json!({
                            "image": {
                                "format": image_format_from_mime(mime_type),
                                "source": { "bytes": strip_data_uri_prefix(uri) },
                            }
                        }),
                    );
                } else {
                    warnings.push(format!(
                        "Bedrock Converse audio block `{}` emitted as text placeholder",
                        block.id
                    ));
                    push_anthropic_message(
                        &mut messages,
                        "user",
                        json!({ "text": format!("[audio id={} mime={}]", block.id, mime_type) }),
                    );
                }
            }
            _ => {}
        }
    }

    all_tools.sort_by(|a, b| a.name.cmp(&b.name));
    let mut bedrock_tools: Vec<Value> = all_tools
        .into_iter()
        .map(|t| {
            json!({
                "toolSpec": {
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": {
                        "json": canonicalize_json_value(&t.input_schema),
                    }
                }
            })
        })
        .collect();
    if tools_want_breakpoint && !bedrock_tools.is_empty() {
        bedrock_tools.push(json!({ "cachePoint": { "type": "default" } }));
        breakpoints_placed += 1;
    }

    let mut body = Map::new();
    if !system_blocks.is_empty() {
        body.insert("system".to_owned(), Value::Array(system_blocks));
    }
    if !bedrock_tools.is_empty() {
        body.insert("toolConfig".to_owned(), json!({ "tools": bedrock_tools }));
    }
    body.insert("messages".to_owned(), Value::Array(messages));

    let mut inf_cfg = Map::new();
    if let Some(max_tok) = options.max_tokens {
        inf_cfg.insert("maxTokens".to_owned(), json!(max_tok));
    }
    if let Some(temp) = options.temperature {
        inf_cfg.insert("temperature".to_owned(), json!(temp));
    }
    if !inf_cfg.is_empty() {
        body.insert("inferenceConfig".to_owned(), Value::Object(inf_cfg));
    }

    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    if let Some(ref sh) = stable_hash {
        headers.insert("x-ctxir-stable-prefix-hash".to_owned(), sh.clone());
    }

    CompiledRequest {
        provider: Provider::BedrockConverse,
        model: options.model.clone(),
        payload: canonicalize_json_value(&Value::Object(body)),
        headers,
        stable_prefix_hash: stable_hash,
        root_prefix_hash: root_hash,
        cache_breakpoints_placed: breakpoints_placed,
        estimated_tokens: frame.estimated_tokens(),
        warnings,
    }
}

/// Compile a slice of blocks helper used only in tests/debug.
#[allow(dead_code)]
fn _assert_block_ref(_: &ContextBlock) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::{Provenance, ToolDef};
    use crate::context::MemoryOrdering;

    fn sample_frame() -> ContextFrame {
        ContextFrame::new()
            .with_memory_ordering(MemoryOrdering::SortById)
            .with_pinned_prefix("sys", "You are an infrastructure SRE assistant.")
            .unwrap()
            .with_tool_set(
                "mcp",
                vec![
                    ToolDef::new(
                        "prom_query",
                        "Run PromQL",
                        json!({"properties": {"expr": {"type": "string"}}, "type": "object"}),
                    )
                    .unwrap(),
                    ToolDef::new(
                        "kubectl_get",
                        "List k8s objects",
                        json!({"type": "object", "properties": {"kind": {"type": "string"}}}),
                    )
                    .unwrap(),
                ],
            )
            .unwrap()
            .with_memory_slice(
                "rb-1",
                "Check vLLM KV cache pressure first.",
                Some(
                    Provenance::new("kb://vllm")
                        .with_version("v3")
                        .with_scope("infra"),
                ),
            )
            .unwrap()
            .with_turn("u1", Role::User, "Why is TTFT spiking?", None, None)
            .unwrap()
            .with_turn("a1", Role::Assistant, "Inspecting GPU pods.", None, None)
            .unwrap()
            .with_turn(
                "tool-1",
                Role::Tool,
                "{\"hit_ratio\": 0.12}",
                Some("call_1".to_owned()),
                Some("prom_query".to_owned()),
            )
            .unwrap()
            .with_ephemeral("clock", "2026-12-22T15:00:00Z")
            .unwrap()
    }

    #[test]
    fn compiles_openai_and_vllm_with_sorted_tools_and_ephemeral_last() {
        let frame = sample_frame();
        let oa = compile_frame(
            &frame,
            Provider::OpenAi,
            &CompileOptions::new("gpt-4o").with_max_tokens(512),
        );
        assert_eq!(oa.payload["model"], "gpt-4o");
        assert!(oa.payload["prompt_cache_key"]
            .as_str()
            .unwrap()
            .starts_with("ctxir:"));
        let tools = oa.payload["tools"].as_array().unwrap();
        assert_eq!(tools[0]["function"]["name"], "kubectl_get");
        assert_eq!(tools[1]["function"]["name"], "prom_query");
        let msgs = oa.payload["messages"].as_array().unwrap();
        assert!(msgs
            .last()
            .unwrap()["content"]
            .as_str()
            .unwrap()
            .contains("[ephemeral id=clock]"));

        let vllm = compile_frame(
            &frame,
            Provider::Vllm,
            &CompileOptions::new("meta-llama/Llama-3.3-70B-Instruct"),
        );
        assert!(vllm.headers.contains_key("x-ctxir-stable-prefix-hash"));
        assert!(vllm.headers.contains_key("x-request-affinity-key"));
        assert!(vllm.payload.get("prompt_cache_key").is_none());
    }

    #[test]
    fn compiles_anthropic_with_cache_control_breakpoints_and_tool_result() {
        let frame = sample_frame();
        let req = compile_frame(
            &frame,
            Provider::Anthropic,
            &CompileOptions::new("claude-sonnet-4-20250514").with_anthropic_cache_ttl("1h"),
        );

        assert_eq!(req.cache_breakpoints_placed, 2); // pinned_prefix + last tool
        assert_eq!(
            req.headers.get("anthropic-beta").map(String::as_str),
            Some("extended-cache-ttl-2025-04-11")
        );
        let sys = req.payload["system"].as_array().unwrap();
        assert_eq!(sys[0]["cache_control"]["type"], "ephemeral");
        assert_eq!(sys[0]["cache_control"]["ttl"], "1h");
        let tools = req.payload["tools"].as_array().unwrap();
        assert_eq!(tools.last().unwrap()["cache_control"]["type"], "ephemeral");

        // tool-1 (user/tool_result) + ephemeral clock (user/text) merged into trailing user message
        let msgs = req.payload["messages"].as_array().unwrap();
        let last_parts = msgs.last().unwrap()["content"].as_array().unwrap();
        assert_eq!(last_parts[0]["type"], "tool_result");
        assert_eq!(last_parts[0]["tool_use_id"], "call_1");
        assert!(last_parts[1]["text"]
            .as_str()
            .unwrap()
            .contains("[ephemeral id=clock]"));
    }

    #[test]
    fn compiles_gemini_with_system_instruction_function_decls_and_model_role() {
        let frame = sample_frame();
        let req = compile_frame(
            &frame,
            Provider::Gemini,
            &CompileOptions::new("gemini-2.5-pro")
                .with_max_tokens(1024)
                .with_temperature(0.2),
        );

        let sys_parts = req.payload["systemInstruction"]["parts"].as_array().unwrap();
        assert_eq!(sys_parts.len(), 2); // pinned_prefix + memory_slice
        let decls = req.payload["tools"][0]["functionDeclarations"]
            .as_array()
            .unwrap();
        assert_eq!(decls[0]["name"], "kubectl_get");
        assert_eq!(decls[1]["name"], "prom_query");
        let contents = req.payload["contents"].as_array().unwrap();
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(
            contents[2]["parts"][0]["functionResponse"]["name"],
            "prom_query"
        );
        assert_eq!(req.payload["generationConfig"]["maxOutputTokens"], 1024);
    }

    #[test]
    fn ephemeral_update_keeps_stable_prefix_and_compiled_system_identical() {
        let f1 = sample_frame();
        let f2 = f1.upsert_ephemeral("clock", "2026-12-22T15:05:00Z").unwrap();

        let c1 = compile_frame(&f1, Provider::Anthropic, &CompileOptions::new("claude-sonnet"));
        let c2 = compile_frame(&f2, Provider::Anthropic, &CompileOptions::new("claude-sonnet"));

        assert_eq!(c1.stable_prefix_hash, c2.stable_prefix_hash);
        assert_eq!(c1.payload["system"], c2.payload["system"]);
        assert_eq!(c1.payload["tools"], c2.payload["tools"]);
    }

    #[test]
    fn compiles_openai_responses_and_multimodal_media_blocks() {
        let frame = ContextFrame::new()
            .with_pinned_prefix("sys", "Vision SRE assistant.")
            .unwrap()
            .with_media(
                "arch-diagram",
                Stratum::MemorySlice,
                MediaKind::Image,
                "image/png",
                "https://example.com/cluster.png",
                Some("Cluster topology diagram".to_owned()),
                Some(512),
            )
            .unwrap()
            .with_turn("u1", Role::User, "Identify bottleneck.", None, None)
            .unwrap();

        let resp_api = compile_frame(
            &frame,
            Provider::OpenAiResponses,
            &CompileOptions::new("gpt-4o").with_max_tokens(256),
        );
        assert_eq!(resp_api.payload["instructions"], "Vision SRE assistant.");
        assert_eq!(resp_api.payload["max_output_tokens"], 256);
        assert!(resp_api.payload["prompt_cache_key"]
            .as_str()
            .unwrap()
            .starts_with("ctxir:"));

        let ant = compile_frame(&frame, Provider::Anthropic, &CompileOptions::new("claude-sonnet"));
        assert_eq!(ant.cache_breakpoints_placed, 2); // pinned_prefix + media in MemorySlice

        let gem = compile_frame(&frame, Provider::Gemini, &CompileOptions::new("gemini-2.5-pro"));
        let parts = gem.payload["contents"][0]["parts"].as_array().unwrap();
        assert!(parts.iter().any(|p| p.get("fileData").is_some()));

        let bedrock = compile_frame(
            &frame,
            Provider::BedrockConverse,
            &CompileOptions::new("anthropic.claude-3-5-sonnet-20241022-v2:0").with_max_tokens(512),
        );
        assert_eq!(bedrock.cache_breakpoints_placed, 1); // pinned_prefix cachePoint
        assert_eq!(bedrock.payload["inferenceConfig"]["maxTokens"], 512);
        let sys = bedrock.payload["system"].as_array().unwrap();
        assert_eq!(sys[1]["cachePoint"]["type"], "default");
    }
}
