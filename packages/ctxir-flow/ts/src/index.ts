import { createHash } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";

export type ProviderName = "ollama" | "openai" | "anthropic" | "proxy" | "mock";

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string | null;
  tool_calls?: Array<{
    id: string;
    type: "function";
    function: { name: string; arguments: string };
  }>;
  tool_call_id?: string;
}

export interface ToolCallRequest {
  id: string;
  name: string;
  arguments: string;
}

export interface ModelResponse {
  text: string;
  model: string;
  provider: string;
  toolCalls: ToolCallRequest[];
  promptTokens: number;
  cachedTokens: number | null;
  completionTokens: number;
  latencyMs: number;
  ttftMs: number | null;
  spilloverReason: string | null;
  raw?: unknown;
}

export interface ModelCallOptions {
  tools?: Array<Record<string, unknown>>;
  temperature?: number;
  maxTokens?: number;
  extraHeaders?: Record<string, string>;
}

export interface StreamChunk {
  delta: string;
  finalResponse?: ModelResponse;
}

export interface FlowModel {
  readonly modelName: string;
  readonly providerName: string;
  complete(messages: ChatMessage[], options?: ModelCallOptions): Promise<ModelResponse>;
  streamComplete(messages: ChatMessage[], options?: ModelCallOptions): AsyncGenerator<StreamChunk, void, unknown>;
}

export interface ToolSpec {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
  execute: (args: Record<string, unknown>) => Promise<unknown> | unknown;
}

export interface McpMountResult {
  serverName: string;
  transport: "http";
  fingerprint: string;
  toolNames: string[];
}

export interface AgentContext {
  task: string;
  sharedState: Record<string, unknown>;
  previousOutputs: Record<string, unknown>;
  rootPrefixHash: string;
}

export interface AgentSpec<TOutput = unknown> {
  name: string;
  instructions: string;
  promptBuilder?: (ctx: AgentContext) => string;
  parseOutput?: (rawText: string) => TOutput;
  model?: FlowModel;
  maxToolRounds?: number;
  maxRetries?: number;
  temperature?: number;
  maxTokens?: number;
}

export interface StepRecord {
  agent: string;
  model: string;
  provider: string;
  text: string;
  output: unknown;
  rootPrefixHash: string;
  simCacheHitRatio: number;
  realCacheHitRatio: number | null;
  promptTokens: number;
  cachedTokens: number;
  estCostUsd: number;
  estSavingsUsd: number;
  latencyMs: number;
  ttftMs: number | null;
  toolCallsExecuted: number;
  retries: number;
  spilloverReason: string | null;
}

export type StreamEventKind =
  | "agent_start"
  | "token"
  | "tool_call"
  | "tool_result"
  | "agent_done"
  | "flow_done";

export interface StreamEvent {
  kind: StreamEventKind;
  agent: string;
  text?: string;
  ttftMs?: number | null;
  toolName?: string;
  step?: StepRecord;
  result?: FlowRunResult;
}

export class BudgetExceededError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BudgetExceededError";
  }
}

export class CacheGateError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CacheGateError";
  }
}

/** Recursively sort object keys for deterministic JSON serialization. */
export function canonicalizeJson(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(canonicalizeJson);
  }
  if (value !== null && typeof value === "object") {
    const record = value as Record<string, unknown>;
    const sorted: Record<string, unknown> = {};
    for (const key of Object.keys(record).sort()) {
      sorted[key] = canonicalizeJson(record[key]);
    }
    return sorted;
  }
  return value;
}

export function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

export function estimateTokens(text: string): number {
  return Math.max(1, Math.ceil(text.length / 4));
}

export function estimateMessagesTokens(messages: ChatMessage[]): number {
  let chars = 0;
  for (const m of messages) {
    chars += (m.content ?? "").length + 16;
    if (m.tool_calls) {
      chars += JSON.stringify(m.tool_calls).length;
    }
  }
  return Math.max(1, Math.ceil(chars / 4));
}

export function extractJsonObject(rawText: string): string {
  const trimmed = rawText.trim();
  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced && fenced[1]) {
    return fenced[1].trim();
  }
  const firstBrace = trimmed.indexOf("{");
  const lastBrace = trimmed.lastIndexOf("}");
  if (firstBrace >= 0 && lastBrace > firstBrace) {
    return trimmed.slice(firstBrace, lastBrace + 1);
  }
  return trimmed;
}

export function fingerprintTools(tools: ToolSpec[]): string {
  if (tools.length === 0) {
    return "";
  }
  const canonical = [...tools]
    .sort((a, b) => a.name.localeCompare(b.name))
    .map((t) => ({
      name: t.name,
      description: t.description,
      parameters: canonicalizeJson(t.parameters),
    }));
  return sha256Hex(JSON.stringify(canonical));
}

function normalizeOllamaMessages(messages: ChatMessage[]): Array<Record<string, unknown>> {
  return messages.map((m) => {
    const out: Record<string, unknown> = {
      role: m.role,
      content: m.content ?? "",
    };
    if (m.tool_calls && m.tool_calls.length > 0) {
      out.tool_calls = m.tool_calls.map((tc) => {
        let parsedArgs: Record<string, unknown> = {};
        try {
          parsedArgs = tc.function.arguments ? (JSON.parse(tc.function.arguments) as Record<string, unknown>) : {};
        } catch {
          parsedArgs = { raw: tc.function.arguments };
        }
        return {
          type: "function",
          function: {
            name: tc.function.name,
            arguments: parsedArgs,
          },
        };
      });
    }
    return out;
  });
}

export interface ModelConfig {
  model: string;
  provider?: ProviderName;
  baseUrl?: string;
  apiKey?: string;
  timeoutMs?: number;
  numCtx?: number;
}

export class Model implements FlowModel {
  readonly modelName: string;
  readonly providerName: ProviderName;
  readonly baseUrl: string;
  readonly apiKey?: string;
  readonly timeoutMs: number;
  readonly numCtx?: number;

  constructor(cfg: ModelConfig) {
    this.modelName = cfg.model;
    this.providerName = cfg.provider ?? "openai";
    this.baseUrl = (cfg.baseUrl ?? "http://127.0.0.1:11434").replace(/\/+$/, "");
    this.apiKey = cfg.apiKey;
    this.timeoutMs = cfg.timeoutMs ?? 120_000;
    this.numCtx = cfg.numCtx;
  }

  static ollama(model = "lfm3:latest", opts?: { baseUrl?: string; timeoutMs?: number; numCtx?: number }): Model {
    return new Model({
      model,
      provider: "ollama",
      baseUrl: opts?.baseUrl ?? "http://127.0.0.1:11434",
      timeoutMs: opts?.timeoutMs,
      numCtx: opts?.numCtx,
    });
  }

  static openai(model = "gpt-4o-mini", opts?: { baseUrl?: string; apiKey?: string; timeoutMs?: number }): Model {
    return new Model({
      model,
      provider: "openai",
      baseUrl: opts?.baseUrl ?? "https://api.openai.com",
      apiKey: opts?.apiKey ?? process.env.OPENAI_API_KEY,
      timeoutMs: opts?.timeoutMs,
    });
  }

  static anthropic(
    model = "claude-sonnet-4-5",
    opts?: { baseUrl?: string; apiKey?: string; timeoutMs?: number },
  ): Model {
    return new Model({
      model,
      provider: "anthropic",
      baseUrl: opts?.baseUrl ?? "https://api.anthropic.com",
      apiKey: opts?.apiKey ?? process.env.ANTHROPIC_API_KEY,
      timeoutMs: opts?.timeoutMs,
    });
  }

  static proxy(model: string, opts?: { baseUrl?: string; apiKey?: string; timeoutMs?: number }): Model {
    return new Model({
      model,
      provider: "proxy",
      baseUrl: opts?.baseUrl ?? "http://127.0.0.1:8787",
      apiKey: opts?.apiKey,
      timeoutMs: opts?.timeoutMs,
    });
  }

  private buildRequest(
    messages: ChatMessage[],
    options: ModelCallOptions | undefined,
    stream: boolean,
  ): { url: string; headers: Record<string, string>; body: Record<string, unknown> } {
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      ...(options?.extraHeaders ?? {}),
    };
    const temperature = options?.temperature ?? 0;

    if (this.providerName === "ollama") {
      const opts: Record<string, unknown> = { temperature };
      if (options?.maxTokens !== undefined) opts.num_predict = options.maxTokens;
      if (this.numCtx !== undefined) opts.num_ctx = this.numCtx;
      const body: Record<string, unknown> = {
        model: this.modelName,
        messages: normalizeOllamaMessages(messages),
        stream,
        options: opts,
      };
      if (options?.tools && options.tools.length > 0) body.tools = options.tools;
      return { url: `${this.baseUrl}/api/chat`, headers, body };
    }

    if (this.providerName === "anthropic") {
      if (this.apiKey) headers["x-api-key"] = this.apiKey;
      headers["anthropic-version"] = "2023-06-01";
      const sysParts = messages.filter((m) => m.role === "system").map((m) => m.content ?? "");
      const chatMsgs = messages.filter((m) => m.role !== "system");
      const body: Record<string, unknown> = {
        model: this.modelName,
        max_tokens: options?.maxTokens ?? 1024,
        temperature,
        messages: chatMsgs,
        stream,
      };
      if (sysParts.length > 0) {
        body.system = [{ type: "text", text: sysParts.join("\n\n"), cache_control: { type: "ephemeral" } }];
      }
      return { url: `${this.baseUrl}/v1/messages`, headers, body };
    }

    if (this.apiKey) headers.Authorization = `Bearer ${this.apiKey}`;
    const url = this.baseUrl.endsWith("/v1")
      ? `${this.baseUrl}/chat/completions`
      : `${this.baseUrl}/v1/chat/completions`;
    const body: Record<string, unknown> = {
      model: this.modelName,
      messages,
      temperature,
      stream,
    };
    if (stream) body.stream_options = { include_usage: true };
    if (options?.maxTokens !== undefined) body.max_tokens = options.maxTokens;
    if (options?.tools && options.tools.length > 0) body.tools = options.tools;
    return { url, headers, body };
  }

  async complete(messages: ChatMessage[], options?: ModelCallOptions): Promise<ModelResponse> {
    const { url, headers, body } = this.buildRequest(messages, options, false);
    const t0 = performance.now();
    const res = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(this.timeoutMs),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} from ${url}`);
    }
    const data = (await res.json()) as Record<string, unknown>;
    const latencyMs = Number((performance.now() - t0).toFixed(2));
    const spilloverReason = res.headers.get("x-ctxir-spillover");

    if (this.providerName === "ollama") {
      const msg = (data.message ?? {}) as Record<string, unknown>;
      const rawTcs = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
      const toolCalls: ToolCallRequest[] = rawTcs.map((tc, idx) => {
        const fn = ((tc as Record<string, unknown>).function ?? {}) as Record<string, unknown>;
        const args = typeof fn.arguments === "string" ? fn.arguments : JSON.stringify(fn.arguments ?? {});
        return {
          id: String((tc as Record<string, unknown>).id ?? `ollama_call_${idx + 1}`),
          name: String(fn.name ?? ""),
          arguments: args,
        };
      });
      return {
        text: String(msg.content ?? ""),
        model: String(data.model ?? this.modelName),
        provider: "ollama",
        toolCalls,
        promptTokens: Number(data.prompt_eval_count ?? 0),
        cachedTokens: null,
        completionTokens: Number(data.eval_count ?? 0),
        latencyMs,
        ttftMs: null,
        spilloverReason,
        raw: data,
      };
    }

    if (this.providerName === "anthropic") {
      const blocks = Array.isArray(data.content) ? data.content : [];
      const text = blocks
        .filter((b) => (b as Record<string, unknown>).type === "text")
        .map((b) => String((b as Record<string, unknown>).text ?? ""))
        .join("\n")
        .trim();
      const usage = (data.usage ?? {}) as Record<string, unknown>;
      const cr = Number(usage.cache_read_input_tokens ?? 0);
      const cw = Number(usage.cache_creation_input_tokens ?? 0);
      return {
        text,
        model: String(data.model ?? this.modelName),
        provider: "anthropic",
        toolCalls: [],
        promptTokens: Number(usage.input_tokens ?? 0) + cr + cw,
        cachedTokens: "cache_read_input_tokens" in usage ? cr : null,
        completionTokens: Number(usage.output_tokens ?? 0),
        latencyMs,
        ttftMs: null,
        spilloverReason,
        raw: data,
      };
    }

    const choices = Array.isArray(data.choices) ? data.choices : [];
    const firstChoice = (choices[0] ?? {}) as Record<string, unknown>;
    const msg = (firstChoice.message ?? {}) as Record<string, unknown>;
    const rawTcs = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
    const toolCalls: ToolCallRequest[] = rawTcs.map((tc, idx) => {
      const fn = ((tc as Record<string, unknown>).function ?? {}) as Record<string, unknown>;
      const args = typeof fn.arguments === "string" ? fn.arguments : JSON.stringify(fn.arguments ?? {});
      return {
        id: String((tc as Record<string, unknown>).id ?? `call_${idx + 1}`),
        name: String(fn.name ?? ""),
        arguments: args,
      };
    });
    const usage = (data.usage ?? {}) as Record<string, unknown>;
    const details = (usage.prompt_tokens_details ?? {}) as Record<string, unknown>;
    const cached =
      typeof details.cached_tokens === "number"
        ? details.cached_tokens
        : typeof usage.prompt_cache_hit_tokens === "number"
          ? usage.prompt_cache_hit_tokens
          : null;
    return {
      text: String(msg.content ?? ""),
      model: String(data.model ?? this.modelName),
      provider: this.providerName,
      toolCalls,
      promptTokens: Number(usage.prompt_tokens ?? 0),
      cachedTokens: cached,
      completionTokens: Number(usage.completion_tokens ?? 0),
      latencyMs,
      ttftMs: null,
      spilloverReason,
      raw: data,
    };
  }

  async *streamComplete(
    messages: ChatMessage[],
    options?: ModelCallOptions,
  ): AsyncGenerator<StreamChunk, void, unknown> {
    const { url, headers, body } = this.buildRequest(messages, options, true);
    const t0 = performance.now();
    const res = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(this.timeoutMs),
    });
    if (!res.ok || !res.body) {
      throw new Error(`HTTP ${res.status} streaming from ${url}`);
    }

    const spilloverReason = res.headers.get("x-ctxir-spillover");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let ttftMs: number | null = null;
    const chunks: string[] = [];
    const toolCalls: ToolCallRequest[] = [];
    const tcAcc = new Map<number, { id: string; name: string; arguments: string }>();
    let promptTokens = 0;
    let completionTokens = 0;
    let cachedTokens: number | null = null;
    let finalModel = this.modelName;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? "";
      for (const rawLine of lines) {
        const line = rawLine.trim();
        if (!line) continue;

        if (this.providerName === "ollama") {
          let evt: Record<string, unknown>;
          try {
            evt = JSON.parse(line) as Record<string, unknown>;
          } catch {
            continue;
          }
          if (typeof evt.model === "string") finalModel = evt.model;
          const msg = (evt.message ?? {}) as Record<string, unknown>;
          const delta = String(msg.content ?? "");
          if (delta) {
            if (ttftMs === null) ttftMs = Number((performance.now() - t0).toFixed(2));
            chunks.push(delta);
            yield { delta };
          } else if (msg.thinking && ttftMs === null) {
            ttftMs = Number((performance.now() - t0).toFixed(2));
          }
          if (Array.isArray(msg.tool_calls)) {
            for (const tc of msg.tool_calls) {
              const fn = ((tc as Record<string, unknown>).function ?? {}) as Record<string, unknown>;
              const args = typeof fn.arguments === "string" ? fn.arguments : JSON.stringify(fn.arguments ?? {});
              toolCalls.push({
                id: String((tc as Record<string, unknown>).id ?? `ollama_call_${toolCalls.length + 1}`),
                name: String(fn.name ?? ""),
                arguments: args,
              });
            }
          }
          if (evt.done) {
            promptTokens = Number(evt.prompt_eval_count ?? promptTokens);
            completionTokens = Number(evt.eval_count ?? completionTokens);
          }
        } else {
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === "[DONE]") continue;
          let evt: Record<string, unknown>;
          try {
            evt = JSON.parse(payload) as Record<string, unknown>;
          } catch {
            continue;
          }
          if (typeof evt.model === "string") finalModel = evt.model;
          const choices = Array.isArray(evt.choices) ? evt.choices : [];
          if (choices[0] && typeof choices[0] === "object") {
            const deltaObj = ((choices[0] as Record<string, unknown>).delta ?? {}) as Record<string, unknown>;
            const delta = String(deltaObj.content ?? "");
            if (delta) {
              if (ttftMs === null) ttftMs = Number((performance.now() - t0).toFixed(2));
              chunks.push(delta);
              yield { delta };
            }
            if (Array.isArray(deltaObj.tool_calls)) {
              for (const tc of deltaObj.tool_calls) {
                if (!tc || typeof tc !== "object") continue;
                const tcObj = tc as Record<string, unknown>;
                const idx = Number(tcObj.index ?? 0);
                const cur = tcAcc.get(idx) ?? { id: `call_${idx + 1}`, name: "", arguments: "" };
                if (typeof tcObj.id === "string") cur.id = tcObj.id;
                const fn = (tcObj.function ?? {}) as Record<string, unknown>;
                if (typeof fn.name === "string") cur.name += fn.name;
                if (typeof fn.arguments === "string") cur.arguments += fn.arguments;
                tcAcc.set(idx, cur);
              }
            }
          }
          if (evt.usage && typeof evt.usage === "object") {
            const usage = evt.usage as Record<string, unknown>;
            promptTokens = Number(usage.prompt_tokens ?? promptTokens);
            completionTokens = Number(usage.completion_tokens ?? completionTokens);
            const details = (usage.prompt_tokens_details ?? {}) as Record<string, unknown>;
            if (typeof details.cached_tokens === "number") cachedTokens = details.cached_tokens;
            else if (typeof usage.prompt_cache_hit_tokens === "number") cachedTokens = usage.prompt_cache_hit_tokens;
          }
        }
      }
    }

    for (const idx of [...tcAcc.keys()].sort((a, b) => a - b)) {
      const e = tcAcc.get(idx);
      if (e && e.name) toolCalls.push({ id: e.id, name: e.name, arguments: e.arguments || "{}" });
    }
    const latencyMs = Number((performance.now() - t0).toFixed(2));
    yield {
      delta: "",
      finalResponse: {
        text: chunks.join(""),
        model: finalModel,
        provider: this.providerName,
        toolCalls,
        promptTokens,
        cachedTokens,
        completionTokens,
        latencyMs,
        ttftMs: ttftMs ?? latencyMs,
        spilloverReason,
      },
    };
  }
}

export interface HybridModelOptions {
  local: FlowModel;
  cloud: FlowModel;
  spilloverAboveTokens?: number;
}

export class HybridModel implements FlowModel {
  readonly local: FlowModel;
  readonly cloud: FlowModel;
  readonly spilloverAboveTokens: number;

  constructor(opts: HybridModelOptions) {
    this.local = opts.local;
    this.cloud = opts.cloud;
    this.spilloverAboveTokens = opts.spilloverAboveTokens ?? 3000;
  }

  get modelName(): string {
    return this.local.modelName;
  }

  get providerName(): string {
    return this.local.providerName;
  }

  async complete(messages: ChatMessage[], options?: ModelCallOptions): Promise<ModelResponse> {
    const est = estimateMessagesTokens(messages);
    if (this.spilloverAboveTokens > 0 && est > this.spilloverAboveTokens) {
      const res = await this.cloud.complete(messages, options);
      return { ...res, spilloverReason: "context_overflow" };
    }
    try {
      return await this.local.complete(messages, options);
    } catch {
      const res = await this.cloud.complete(messages, options);
      return { ...res, spilloverReason: "upstream_error" };
    }
  }

  async *streamComplete(
    messages: ChatMessage[],
    options?: ModelCallOptions,
  ): AsyncGenerator<StreamChunk, void, unknown> {
    const est = estimateMessagesTokens(messages);
    if (this.spilloverAboveTokens > 0 && est > this.spilloverAboveTokens) {
      for await (const ch of this.cloud.streamComplete(messages, options)) {
        yield ch.finalResponse
          ? { delta: "", finalResponse: { ...ch.finalResponse, spilloverReason: "context_overflow" } }
          : ch;
      }
      return;
    }
    let emitted = false;
    try {
      for await (const ch of this.local.streamComplete(messages, options)) {
        if (ch.delta) emitted = true;
        yield ch;
      }
    } catch (err) {
      if (emitted) throw err;
      for await (const ch of this.cloud.streamComplete(messages, options)) {
        yield ch.finalResponse
          ? { delta: "", finalResponse: { ...ch.finalResponse, spilloverReason: "upstream_error" } }
          : ch;
      }
    }
  }
}

export class MockModel implements FlowModel {
  readonly modelName: string;
  readonly providerName = "mock";
  readonly calls: Array<{ messages: ChatMessage[]; options?: ModelCallOptions }> = [];
  private readonly responses: Array<string | ModelResponse>;
  private readonly handler?: (messages: ChatMessage[], options?: ModelCallOptions) => string | ModelResponse;

  constructor(opts?: {
    responses?: Array<string | ModelResponse>;
    handler?: (messages: ChatMessage[], options?: ModelCallOptions) => string | ModelResponse;
    model?: string;
  }) {
    this.modelName = opts?.model ?? "mock-model";
    this.responses = [...(opts?.responses ?? [])];
    this.handler = opts?.handler;
  }

  async complete(messages: ChatMessage[], options?: ModelCallOptions): Promise<ModelResponse> {
    this.calls.push({ messages, options });
    const est = estimateMessagesTokens(messages);
    const raw = this.handler ? this.handler(messages, options) : (this.responses.shift() ?? "ok");
    if (typeof raw !== "string") return raw;
    return {
      text: raw,
      model: this.modelName,
      provider: this.providerName,
      toolCalls: [],
      promptTokens: est,
      cachedTokens: this.calls.length > 1 ? Math.floor(est * 0.85) : 0,
      completionTokens: Math.max(1, Math.floor(raw.length / 4)),
      latencyMs: 1.0,
      ttftMs: 0.4,
      spilloverReason: null,
    };
  }

  async *streamComplete(
    messages: ChatMessage[],
    options?: ModelCallOptions,
  ): AsyncGenerator<StreamChunk, void, unknown> {
    const resp = await this.complete(messages, options);
    if (resp.text) {
      const parts = resp.text.split(" ");
      for (let i = 0; i < parts.length; i += 1) {
        yield { delta: i === 0 ? parts[i]! : ` ${parts[i]!}` };
      }
    }
    yield { delta: "", finalResponse: resp };
  }
}

export class FlowRunResult {
  readonly flowName: string;
  readonly task: string;
  readonly rootPrefixHash: string;
  readonly toolsFingerprint: string;
  readonly steps: StepRecord[];
  readonly totalCostUsd: number;
  readonly totalSavingsUsd: number;
  readonly totalPromptTokens: number;
  readonly totalCachedTokens: number;
  readonly avgSimCacheHitRatio: number;
  readonly avgWarmSimCacheHitRatio: number;
  readonly rootPrefixPreserved: boolean;

  constructor(init: {
    flowName: string;
    task: string;
    rootPrefixHash: string;
    toolsFingerprint: string;
    steps: StepRecord[];
  }) {
    this.flowName = init.flowName;
    this.task = init.task;
    this.rootPrefixHash = init.rootPrefixHash;
    this.toolsFingerprint = init.toolsFingerprint;
    this.steps = init.steps;
    this.totalCostUsd = Number(init.steps.reduce((a, s) => a + s.estCostUsd, 0).toFixed(6));
    this.totalSavingsUsd = Number(init.steps.reduce((a, s) => a + s.estSavingsUsd, 0).toFixed(6));
    this.totalPromptTokens = init.steps.reduce((a, s) => a + s.promptTokens, 0);
    this.totalCachedTokens = init.steps.reduce((a, s) => a + s.cachedTokens, 0);
    this.avgSimCacheHitRatio =
      init.steps.length > 0
        ? Number((init.steps.reduce((a, s) => a + s.simCacheHitRatio, 0) / init.steps.length).toFixed(6))
        : 0;
    const warm = init.steps.length > 1 ? init.steps.slice(1) : init.steps;
    this.avgWarmSimCacheHitRatio =
      warm.length > 0 ? Number((warm.reduce((a, s) => a + s.simCacheHitRatio, 0) / warm.length).toFixed(6)) : 0;
    this.rootPrefixPreserved = init.steps.every((s) => s.rootPrefixHash === init.rootPrefixHash);
  }

  get finalText(): string {
    return this.steps.at(-1)?.text ?? "";
  }

  get finalOutput(): unknown {
    return this.steps.at(-1)?.output;
  }

  outputOf(agentName: string): unknown {
    for (let i = this.steps.length - 1; i >= 0; i -= 1) {
      if (this.steps[i]!.agent === agentName) return this.steps[i]!.output;
    }
    throw new Error(`No step recorded for agent "${agentName}"`);
  }

  toTraceDict(): Record<string, unknown> {
    return {
      schema: "ctxir-flow.trace.v1",
      flow_name: this.flowName,
      task: this.task,
      root_prefix_hash: this.rootPrefixHash,
      tools_fingerprint: this.toolsFingerprint,
      root_prefix_preserved: this.rootPrefixPreserved,
      total_cost_usd: this.totalCostUsd,
      total_savings_usd: this.totalSavingsUsd,
      total_prompt_tokens: this.totalPromptTokens,
      total_cached_tokens: this.totalCachedTokens,
      avg_sim_cache_hit_ratio: this.avgSimCacheHitRatio,
      avg_warm_sim_cache_hit_ratio: this.avgWarmSimCacheHitRatio,
      steps: this.steps.map((s) => ({
        agent: s.agent,
        model: s.model,
        provider: s.provider,
        text: s.text,
        output: s.output,
        root_prefix_hash: s.rootPrefixHash,
        sim_cache_hit_ratio: s.simCacheHitRatio,
        real_cache_hit_ratio: s.realCacheHitRatio,
        prompt_tokens: s.promptTokens,
        cached_tokens: s.cachedTokens,
        est_cost_usd: s.estCostUsd,
        est_savings_usd: s.estSavingsUsd,
        latency_ms: s.latencyMs,
        ttft_ms: s.ttftMs,
        tool_calls_executed: s.toolCallsExecuted,
        retries: s.retries,
        spillover_reason: s.spilloverReason,
      })),
    };
  }

  async saveTrace(filePath: string): Promise<string> {
    await mkdir(dirname(filePath), { recursive: true });
    await writeFile(filePath, JSON.stringify(this.toTraceDict(), null, 2), "utf8");
    return filePath;
  }

  assertCacheBudget(opts?: { minWarmHitRatio?: number; maxCostUsd?: number }): void {
    const minHit = opts?.minWarmHitRatio ?? 0.7;
    const violations: string[] = [];
    if (!this.rootPrefixPreserved) violations.push("root KV prefix diverged across steps");
    if (this.steps.length >= 2 && this.avgWarmSimCacheHitRatio + 1e-9 < minHit) {
      violations.push(
        `warm cache hit ratio ${(this.avgWarmSimCacheHitRatio * 100).toFixed(1)}% < required ${(minHit * 100).toFixed(1)}%`,
      );
    }
    if (opts?.maxCostUsd !== undefined && this.totalCostUsd > opts.maxCostUsd + 1e-9) {
      violations.push(`total cost $${this.totalCostUsd.toFixed(6)} > maxCostUsd $${opts.maxCostUsd.toFixed(6)}`);
    }
    if (violations.length > 0) {
      throw new CacheGateError(`ctxir-flow gate failed: ${violations.join("; ")}`);
    }
  }
}

export interface FlowOptions {
  name: string;
  sharedContext: string;
  model: FlowModel;
  sharedDocs?: Record<string, string>;
  tools?: ToolSpec[];
  maxCostUsd?: number;
  usdPerMillionUncached?: number;
  usdPerMillionCached?: number;
}

export class Flow {
  readonly name: string;
  readonly sharedContext: string;
  readonly model: FlowModel;
  readonly sharedDocs: Record<string, string>;
  readonly maxCostUsd?: number;
  private readonly usdUncached: number;
  private readonly usdCached: number;
  private readonly toolsList: ToolSpec[];
  private readonly agentsList: AgentSpec[];
  private readonly seenRoots = new Set<string>();

  constructor(opts: FlowOptions) {
    this.name = opts.name;
    this.sharedContext = opts.sharedContext.trim();
    this.model = opts.model;
    this.sharedDocs = { ...(opts.sharedDocs ?? {}) };
    this.toolsList = [...(opts.tools ?? [])];
    this.agentsList = [];
    this.maxCostUsd = opts.maxCostUsd;
    this.usdUncached = opts.usdPerMillionUncached ?? 1.0;
    this.usdCached = opts.usdPerMillionCached ?? 0.1;
  }

  tool(spec: ToolSpec): this {
    this.toolsList.push(spec);
    return this;
  }

  agent<TOutput = unknown>(spec: AgentSpec<TOutput>): this {
    this.agentsList.push(spec as AgentSpec);
    return this;
  }

  /** Mount a live Streamable HTTP MCP server, deterministically canonicalizing its tool schemas. */
  async mountMcpHttp(
    url: string,
    opts?: { serverName?: string; headers?: Record<string, string>; timeoutMs?: number },
  ): Promise<McpMountResult> {
    const serverName = opts?.serverName ?? "mcp-http";
    const timeoutMs = opts?.timeoutMs ?? 30_000;
    let nextId = 0;

    const rpc = async (method: string, params?: Record<string, unknown>): Promise<unknown> => {
      nextId += 1;
      const reqId = nextId;
      const res = await fetch(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          ...(opts?.headers ?? {}),
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: reqId, method, ...(params ? { params } : {}) }),
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (!res.ok) throw new Error(`MCP HTTP ${res.status} on ${method}`);
      const data = (await res.json()) as Record<string, unknown>;
      if (data.id !== undefined && data.id !== reqId) {
        throw new Error(`MCP HTTP id mismatch: expected ${reqId}, got ${String(data.id)}`);
      }
      if (data.error) throw new Error(`MCP HTTP error (${method}): ${JSON.stringify(data.error)}`);
      return data.result;
    };

    try {
      await rpc("initialize", {
        protocolVersion: "2024-11-05",
        capabilities: {},
        clientInfo: { name: "@ctxir/flow", version: "0.3.0" },
      });
    } catch {
      // Lightweight servers may expose tools/list directly.
    }

    const listRes = (await rpc("tools/list", {})) as { tools?: Array<Record<string, unknown>> } | Array<Record<string, unknown>>;
    const rawTools = Array.isArray(listRes) ? listRes : (listRes?.tools ?? []);
    const sorted = [...rawTools].sort((a, b) => String(a.name ?? "").localeCompare(String(b.name ?? "")));
    const specs: ToolSpec[] = sorted.map((rt) => {
      const name = String(rt.name ?? "");
      const description = String(rt.description ?? `MCP tool ${name}`);
      const schema = canonicalizeJson(rt.inputSchema ?? rt.parameters ?? { type: "object", properties: {} }) as Record<
        string,
        unknown
      >;
      return {
        name,
        description,
        parameters: schema,
        execute: async (args) => {
          const callRes = (await rpc("tools/call", { name, arguments: args })) as Record<string, unknown>;
          if (callRes && Array.isArray(callRes.content)) {
            return callRes.content
              .map((c) => {
                const item = c as Record<string, unknown>;
                return item.type === "text" ? String(item.text ?? "") : JSON.stringify(canonicalizeJson(item));
              })
              .join("\n");
          }
          return JSON.stringify(canonicalizeJson(callRes));
        },
      };
    });

    for (const s of specs) this.toolsList.push(s);
    return {
      serverName,
      transport: "http",
      fingerprint: fingerprintTools(specs),
      toolNames: specs.map((s) => s.name),
    };
  }

  get toolsFingerprint(): string {
    return fingerprintTools(this.toolsList);
  }

  private buildRootSystemPrompt(): { rootText: string; rootHash: string; rootTokens: number } {
    const parts: string[] = [this.sharedContext];
    for (const docId of Object.keys(this.sharedDocs).sort()) {
      parts.push(`[memory_slice:${docId}]\n${this.sharedDocs[docId]}`);
    }
    const rootText = parts.join("\n\n");
    const rootHash = sha256Hex(`${this.toolsFingerprint}\n${rootText}`);
    return { rootText, rootHash, rootTokens: estimateTokens(rootText) };
  }

  private buildWireTools(): Array<Record<string, unknown>> | undefined {
    if (this.toolsList.length === 0) return undefined;
    return [...this.toolsList]
      .sort((a, b) => a.name.localeCompare(b.name))
      .map((t) => ({
        type: "function",
        function: {
          name: t.name,
          description: t.description,
          parameters: canonicalizeJson(t.parameters),
        },
      }));
  }

  private async *executeAgent(
    agent: AgentSpec,
    rootText: string,
    rootHash: string,
    rootTokens: number,
    ctx: AgentContext,
    streaming: boolean,
  ): AsyncGenerator<StreamEvent, StepRecord, unknown> {
    const activeModel = agent.model ?? this.model;
    const userTask = agent.promptBuilder ? agent.promptBuilder(ctx) : ctx.task;
    const turnLines = [`[Agent: ${agent.name}]`, agent.instructions, "", `Task:\n${userTask}`];
    if (Object.keys(ctx.previousOutputs).length > 0) {
      turnLines.push(`\nPrior agent outputs:\n${JSON.stringify(canonicalizeJson(ctx.previousOutputs))}`);
    }

    const messages: ChatMessage[] = [
      { role: "system", content: rootText },
      { role: "user", content: turnLines.join("\n") },
    ];
    const wireTools = this.buildWireTools();
    const toolMap = new Map(this.toolsList.map((t) => [t.name, t]));
    const maxToolRounds = agent.maxToolRounds ?? 4;
    const maxRetries = agent.maxRetries ?? 2;

    const totalEstTokens = estimateMessagesTokens(messages);
    const isWarm = this.seenRoots.has(rootHash);
    this.seenRoots.add(rootHash);
    const simCached = isWarm ? Math.min(rootTokens, totalEstTokens) : 0;
    const simHitRatio = totalEstTokens > 0 ? Number((simCached / totalEstTokens).toFixed(6)) : 0;
    const uncachedToks = Math.max(0, totalEstTokens - simCached);
    const estCostUsd = Number(
      ((uncachedToks * this.usdUncached + simCached * this.usdCached) / 1_000_000).toFixed(6),
    );
    const estSavingsUsd = Number(
      ((simCached * Math.max(0, this.usdUncached - this.usdCached)) / 1_000_000).toFixed(6),
    );

    if (streaming) yield { kind: "agent_start", agent: agent.name };

    let totalToolCalls = 0;
    let toolRoundsUsed = 0;
    let retries = 0;
    let resp: ModelResponse | undefined;
    let parsedOutput: unknown = undefined;
    let firstTtft: number | null = null;

    for (let round = 0; round < Math.max(1, maxToolRounds + maxRetries + 2); round += 1) {
      const allowTools = wireTools && toolRoundsUsed < maxToolRounds ? wireTools : undefined;
      const callOpts: ModelCallOptions = {
        tools: allowTools,
        temperature: agent.temperature ?? 0,
        maxTokens: agent.maxTokens,
        extraHeaders: { "X-Ctxir-Affinity-Key": rootHash },
      };

      if (streaming) {
        const roundT0 = performance.now();
        for await (const chunk of activeModel.streamComplete(messages, callOpts)) {
          if (chunk.delta) {
            if (firstTtft === null) firstTtft = Number((performance.now() - roundT0).toFixed(2));
            yield { kind: "token", agent: agent.name, text: chunk.delta, ttftMs: firstTtft };
          }
          if (chunk.finalResponse) resp = chunk.finalResponse;
        }
      } else {
        resp = await activeModel.complete(messages, callOpts);
      }

      if (!resp) throw new Error(`Agent "${agent.name}" received no response from model`);
      if (firstTtft === null && resp.ttftMs !== null) firstTtft = resp.ttftMs;

      if (resp.toolCalls.length > 0 && allowTools) {
        toolRoundsUsed += 1;
        messages.push({
          role: "assistant",
          content: resp.text || null,
          tool_calls: resp.toolCalls.map((tc) => ({
            id: tc.id,
            type: "function",
            function: { name: tc.name, arguments: tc.arguments },
          })),
        });
        for (const tc of resp.toolCalls) {
          totalToolCalls += 1;
          if (streaming) yield { kind: "tool_call", agent: agent.name, toolName: tc.name, text: tc.arguments };
          const spec = toolMap.get(tc.name);
          let outStr: string;
          if (!spec) {
            outStr = `error: unknown tool "${tc.name}"`;
          } else {
            try {
              const args = tc.arguments ? (JSON.parse(tc.arguments) as Record<string, unknown>) : {};
              const rawOut = await spec.execute(args);
              outStr = typeof rawOut === "string" ? rawOut : JSON.stringify(canonicalizeJson(rawOut));
            } catch (err) {
              outStr = `error executing tool "${tc.name}": ${String(err)}`;
            }
          }
          if (streaming) yield { kind: "tool_result", agent: agent.name, toolName: tc.name, text: outStr };
          messages.push({ role: "tool", tool_call_id: tc.id, content: outStr });
        }
        if (toolRoundsUsed >= maxToolRounds) {
          messages.push({
            role: "user",
            content: "Tool lookup complete. Now produce your final answer without calling any more tools.",
          });
        }
        continue;
      }

      if (agent.parseOutput) {
        try {
          parsedOutput = agent.parseOutput(extractJsonObject(resp.text));
          break;
        } catch (err) {
          if (retries >= maxRetries) {
            throw new Error(`Agent "${agent.name}" failed output validation after ${retries + 1} attempts: ${String(err)}`);
          }
          retries += 1;
          messages.push({ role: "assistant", content: resp.text });
          messages.push({ role: "user", content: `Validation error: ${String(err)}. Return ONLY valid JSON.` });
          continue;
        }
      } else {
        parsedOutput = resp.text;
        break;
      }
    }

    if (!resp) throw new Error(`Agent "${agent.name}" did not complete`);
    const realPt = resp.promptTokens || totalEstTokens;
    const realCt = resp.cachedTokens ?? simCached;
    const realHr =
      resp.cachedTokens !== null && resp.promptTokens > 0
        ? Number((resp.cachedTokens / resp.promptTokens).toFixed(6))
        : null;

    const step: StepRecord = {
      agent: agent.name,
      model: resp.model,
      provider: resp.provider,
      text: resp.text,
      output: parsedOutput,
      rootPrefixHash: rootHash,
      simCacheHitRatio: simHitRatio,
      realCacheHitRatio: realHr,
      promptTokens: realPt,
      cachedTokens: realCt,
      estCostUsd,
      estSavingsUsd,
      latencyMs: resp.latencyMs,
      ttftMs: resp.ttftMs ?? firstTtft,
      toolCallsExecuted: totalToolCalls,
      retries,
      spilloverReason: resp.spilloverReason,
    };
    if (streaming) {
      yield { kind: "agent_done", agent: agent.name, text: step.text, ttftMs: step.ttftMs, step };
    }
    return step;
  }

  async run(task: string, sharedState?: Record<string, unknown>): Promise<FlowRunResult> {
    if (this.agentsList.length === 0) throw new Error("No agents registered on Flow");
    const { rootText, rootHash, rootTokens } = this.buildRootSystemPrompt();
    const state = { ...(sharedState ?? {}) };
    const prev: Record<string, unknown> = {};
    const steps: StepRecord[] = [];
    let runningCost = 0;

    for (const ag of this.agentsList) {
      const gen = this.executeAgent(
        ag,
        rootText,
        rootHash,
        rootTokens,
        { task, sharedState: state, previousOutputs: { ...prev }, rootPrefixHash: rootHash },
        false,
      );
      let step: StepRecord | undefined;
      while (true) {
        const nxt = await gen.next();
        if (nxt.done) {
          step = nxt.value;
          break;
        }
      }
      steps.push(step);
      prev[ag.name] = step.output;
      runningCost += step.estCostUsd;
      if (this.maxCostUsd !== undefined && runningCost > this.maxCostUsd + 1e-9) {
        throw new BudgetExceededError(
          `Flow "${this.name}" exceeded maxCostUsd=$${this.maxCostUsd.toFixed(6)} (spent $${runningCost.toFixed(6)})`,
        );
      }
    }

    return new FlowRunResult({
      flowName: this.name,
      task,
      rootPrefixHash: rootHash,
      toolsFingerprint: this.toolsFingerprint,
      steps,
    });
  }

  async runParallel(task: string, sharedState?: Record<string, unknown>): Promise<FlowRunResult> {
    if (this.agentsList.length === 0) throw new Error("No agents registered on Flow");
    const { rootText, rootHash, rootTokens } = this.buildRootSystemPrompt();
    const state = { ...(sharedState ?? {}) };

    const steps = await Promise.all(
      this.agentsList.map(async (ag) => {
        const gen = this.executeAgent(
          ag,
          rootText,
          rootHash,
          rootTokens,
          { task, sharedState: { ...state }, previousOutputs: {}, rootPrefixHash: rootHash },
          false,
        );
        while (true) {
          const nxt = await gen.next();
          if (nxt.done) return nxt.value;
        }
      }),
    );

    const res = new FlowRunResult({
      flowName: this.name,
      task,
      rootPrefixHash: rootHash,
      toolsFingerprint: this.toolsFingerprint,
      steps,
    });
    if (this.maxCostUsd !== undefined && res.totalCostUsd > this.maxCostUsd + 1e-9) {
      throw new BudgetExceededError(
        `Parallel flow "${this.name}" exceeded maxCostUsd=$${this.maxCostUsd.toFixed(6)}`,
      );
    }
    return res;
  }

  async *stream(task: string, sharedState?: Record<string, unknown>): AsyncGenerator<StreamEvent, void, unknown> {
    if (this.agentsList.length === 0) throw new Error("No agents registered on Flow");
    const { rootText, rootHash, rootTokens } = this.buildRootSystemPrompt();
    const state = { ...(sharedState ?? {}) };
    const prev: Record<string, unknown> = {};
    const steps: StepRecord[] = [];
    let runningCost = 0;

    for (const ag of this.agentsList) {
      const gen = this.executeAgent(
        ag,
        rootText,
        rootHash,
        rootTokens,
        { task, sharedState: state, previousOutputs: { ...prev }, rootPrefixHash: rootHash },
        true,
      );
      let step: StepRecord | undefined;
      while (true) {
        const nxt = await gen.next();
        if (nxt.done) {
          step = nxt.value;
          break;
        }
        yield nxt.value;
      }
      steps.push(step);
      prev[ag.name] = step.output;
      runningCost += step.estCostUsd;
      if (this.maxCostUsd !== undefined && runningCost > this.maxCostUsd + 1e-9) {
        throw new BudgetExceededError(
          `Flow "${this.name}" exceeded maxCostUsd=$${this.maxCostUsd.toFixed(6)}`,
        );
      }
    }

    const result = new FlowRunResult({
      flowName: this.name,
      task,
      rootPrefixHash: rootHash,
      toolsFingerprint: this.toolsFingerprint,
      steps,
    });
    yield { kind: "flow_done", agent: "", text: result.finalText, result };
  }
}
