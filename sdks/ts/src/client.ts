import type {
  AdminPolicyResponse,
  AdminTenantsResponse,
  CtxirClientOptions,
  CtxirResponseMeta,
  FetchLike,
  HealthResponse,
  InspectResponse,
  InspectRoutePath,
  MetricsSnapshot,
  PolicyReloadResponse,
  ProxyCallResult,
  RequestCallOptions,
  SdkFetchOptions,
} from "./types.ts";

export class CtxirHttpError extends Error {
  readonly status: number;
  readonly body: unknown;
  readonly retryAfterSeconds: number | null;

  constructor(status: number, message: string, body: unknown, retryAfterSeconds: number | null) {
    super(message);
    this.name = "CtxirHttpError";
    this.status = status;
    this.body = body;
    this.retryAfterSeconds = retryAfterSeconds;
  }

  get isUnauthorized(): boolean {
    return this.status === 401;
  }

  get isPolicyDenied(): boolean {
    return this.status === 403;
  }

  get isRateLimited(): boolean {
    return this.status === 429 && !this.isQuotaExceeded && !this.isBudgetExceeded;
  }

  get isQuotaExceeded(): boolean {
    if (this.status !== 429 || typeof this.body !== "object" || this.body === null) {
      return false;
    }
    const err = (this.body as Record<string, unknown>).error;
    return typeof err === "string" && err.toLowerCase().includes("quota");
  }

  get isBudgetExceeded(): boolean {
    if (this.status !== 429 || typeof this.body !== "object" || this.body === null) {
      return false;
    }
    const err = (this.body as Record<string, unknown>).error;
    return typeof err === "string" && err.toLowerCase().includes("budget");
  }
}

function parseOptionalInt(val: string | null): number | null {
  if (val === null || val.trim() === "") return null;
  const n = Number.parseInt(val, 10);
  return Number.isNaN(n) ? null : n;
}

function parseOptionalFloat(val: string | null): number | null {
  if (val === null || val.trim() === "") return null;
  const n = Number.parseFloat(val);
  return Number.isNaN(n) ? null : n;
}

/**
 * Verify a ctxir `X-Ctxir-Signature-256: sha256=<hex>` webhook signature using
 * standard WebCrypto (`crypto.subtle`, works in Node >=18, Deno, Bun, Cloudflare Workers, and browsers).
 */
export async function verifyWebhookSignature(
  payload: string | Uint8Array,
  signatureHeader: string | null | undefined,
  secret: string,
): Promise<boolean> {
  if (!signatureHeader || !secret) return false;
  const trimmed = signatureHeader.trim();
  const hexPart = trimmed.startsWith("sha256=") ? trimmed.slice(7) : trimmed;
  if (hexPart.length !== 64 || !/^[0-9a-fA-F]{64}$/.test(hexPart)) {
    return false;
  }
  const encoder = new TextEncoder();
  const keyBytes = encoder.encode(secret);
  const bodyBytes = typeof payload === "string" ? encoder.encode(payload) : payload;
  const cryptoKey = await globalThis.crypto.subtle.importKey(
    "raw",
    keyBytes,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const sigBuf = await globalThis.crypto.subtle.sign("HMAC", cryptoKey, bodyBytes);
  const expected = new Uint8Array(sigBuf);
  const provided = new Uint8Array(32);
  for (let i = 0; i < 32; i++) {
    provided[i] = Number.parseInt(hexPart.slice(i * 2, i * 2 + 2), 16);
  }
  let diff = 0;
  for (let i = 0; i < 32; i++) {
    diff |= (expected[i] ?? 0) ^ (provided[i] ?? 0);
  }
  return diff === 0;
}

/** Extract structured `X-Ctxir-*`, `X-RateLimit-*`, and tenant quota headers from a proxy `Response`. */
export function extractCtxirMeta(headers: Headers): CtxirResponseMeta {
  const rlLimit = parseOptionalInt(headers.get("x-ratelimit-limit"));
  const rlRem = parseOptionalInt(headers.get("x-ratelimit-remaining"));
  const qUsed = parseOptionalInt(headers.get("x-ctxir-tenant-tokens-used"));
  const qRem = parseOptionalInt(headers.get("x-ctxir-tenant-tokens-remaining"));
  const qLimit = parseOptionalInt(headers.get("x-ctxir-tenant-tokens-limit"));
  const bUsed = parseOptionalFloat(headers.get("x-ctxir-tenant-budget-used-usd"));
  const bRem = parseOptionalFloat(headers.get("x-ctxir-tenant-budget-remaining-usd"));
  const bLimit = parseOptionalFloat(headers.get("x-ctxir-tenant-budget-limit-usd"));

  return {
    autoHealed: headers.get("x-ctxir-auto-healed") === "true",
    extractedCount: parseOptionalInt(headers.get("x-ctxir-extracted-count")) ?? 0,
    stablePrefixHash: headers.get("x-ctxir-stable-prefix-hash"),
    affinityKey: headers.get("x-ctxir-affinity-key"),
    targetReplica: headers.get("x-ctxir-target-replica"),
    simCacheHit: parseOptionalFloat(headers.get("x-ctxir-sim-cache-hit")),
    estimatedCostUsd: parseOptionalFloat(headers.get("x-ctxir-est-cost-usd")),
    estimatedSavingsUsd: parseOptionalFloat(headers.get("x-ctxir-est-savings-usd")),
    upstreamPromptTokens: parseOptionalInt(headers.get("x-ctxir-upstream-prompt-tokens")),
    upstreamCachedTokens: parseOptionalInt(headers.get("x-ctxir-upstream-cached-tokens")),
    diffHealedLines: parseOptionalInt(headers.get("x-ctxir-diff-healed-lines")) ?? 0,
    compactedTools: parseOptionalInt(headers.get("x-ctxir-compacted-tools")) ?? 0,
    queueReordered: headers.get("x-ctxir-queue-reordered") === "true",
    spilloverReason: headers.get("x-ctxir-spillover"),
    rateLimit:
      rlLimit !== null && rlRem !== null ? { limit: rlLimit, remaining: rlRem } : null,
    tenantQuota:
      qUsed !== null && qRem !== null && qLimit !== null
        ? { used: qUsed, remaining: qRem, limit: qLimit }
        : null,
    tenantBudget:
      bUsed !== null && bRem !== null && bLimit !== null
        ? { usedUsd: bUsed, remainingUsd: bRem, limitUsd: bLimit }
        : null,
  };
}

export class CtxirClient {
  readonly baseUrl: string;
  private readonly proxyApiKey?: string;
  private readonly defaultTenant?: string;
  private readonly upstreamApiKey?: string;
  private readonly fetchImpl: FetchLike;

  constructor(options: CtxirClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:8787").replace(/\/+$/, "");
    this.proxyApiKey = options.proxyApiKey;
    this.defaultTenant = options.tenant;
    this.upstreamApiKey = options.upstreamApiKey;
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
  }

  private buildHeaders(opts?: RequestCallOptions, includeJson = false): Headers {
    const hdrs = new Headers();
    if (includeJson) {
      hdrs.set("Content-Type", "application/json");
    }
    if (this.proxyApiKey) {
      hdrs.set("X-Ctxir-Api-Key", this.proxyApiKey);
    }
    const tenant = opts?.tenant ?? this.defaultTenant;
    if (tenant) {
      hdrs.set("X-Ctxir-Tenant", tenant);
    }
    if (this.upstreamApiKey) {
      hdrs.set("Authorization", `Bearer ${this.upstreamApiKey}`);
    }
    if (opts?.headers) {
      for (const [k, v] of Object.entries(opts.headers)) {
        hdrs.set(k, v);
      }
    }
    return hdrs;
  }

  private async throwForError(res: Response): Promise<never> {
    const raw = await res.text();
    let body: unknown = raw;
    let message = `ctxir proxy HTTP ${res.status}`;
    try {
      const parsed: unknown = JSON.parse(raw);
      body = parsed;
      if (typeof parsed === "object" && parsed !== null && "error" in parsed) {
        const err = (parsed as Record<string, unknown>).error;
        if (typeof err === "string") {
          message = `ctxir proxy HTTP ${res.status}: ${err}`;
        }
      }
    } catch {
      // Keep plain-text error body
    }
    const retryAfter = parseOptionalInt(res.headers.get("retry-after"));
    throw new CtxirHttpError(res.status, message, body, retryAfter);
  }

  async health(signal?: AbortSignal): Promise<HealthResponse> {
    const res = await this.fetchImpl(`${this.baseUrl}/health`, { method: "GET", signal });
    if (!res.ok) await this.throwForError(res);
    return (await res.json()) as HealthResponse;
  }

  async metrics(signal?: AbortSignal): Promise<MetricsSnapshot> {
    const res = await this.fetchImpl(`${this.baseUrl}/metrics`, { method: "GET", signal });
    if (!res.ok) await this.throwForError(res);
    return (await res.json()) as MetricsSnapshot;
  }

  async prometheus(signal?: AbortSignal): Promise<string> {
    const res = await this.fetchImpl(`${this.baseUrl}/metrics/prometheus`, {
      method: "GET",
      signal,
    });
    if (!res.ok) await this.throwForError(res);
    return await res.text();
  }

  async openApi(signal?: AbortSignal): Promise<Record<string, unknown>> {
    const res = await this.fetchImpl(`${this.baseUrl}/openapi.json`, { method: "GET", signal });
    if (!res.ok) await this.throwForError(res);
    return (await res.json()) as Record<string, unknown>;
  }

  async inspect(
    body: Record<string, unknown>,
    path: InspectRoutePath = "/v1/chat/completions",
    opts?: RequestCallOptions,
  ): Promise<InspectResponse> {
    const res = await this.fetchImpl(`${this.baseUrl}/ui/inspect`, {
      method: "POST",
      headers: this.buildHeaders(opts, true),
      body: JSON.stringify({ path, body }),
      signal: opts?.signal,
    });
    if (!res.ok) await this.throwForError(res);
    return (await res.json()) as InspectResponse;
  }

  /** Trigger a zero-downtime hot-reload of the proxy's configured `--policy-file`. */
  async reloadPolicy(opts?: RequestCallOptions): Promise<PolicyReloadResponse> {
    const res = await this.fetchImpl(`${this.baseUrl}/admin/policy/reload`, {
      method: "POST",
      headers: this.buildHeaders(opts, false),
      signal: opts?.signal,
    });
    if (!res.ok) await this.throwForError(res);
    return (await res.json()) as PolicyReloadResponse;
  }

  /** Retrieve sanitized active per-tenant policy tiers and reload counters (`GET /admin/policy`). */
  async getPolicy(opts?: RequestCallOptions): Promise<AdminPolicyResponse> {
    const res = await this.fetchImpl(`${this.baseUrl}/admin/policy`, {
      method: "GET",
      headers: this.buildHeaders(opts, false),
      signal: opts?.signal,
    });
    if (!res.ok) await this.throwForError(res);
    return (await res.json()) as AdminPolicyResponse;
  }

  /** List configured and active tenants with live daily token utilization (`GET /admin/tenants`). */
  async getTenants(opts?: RequestCallOptions): Promise<AdminTenantsResponse> {
    const res = await this.fetchImpl(`${this.baseUrl}/admin/tenants`, {
      method: "GET",
      headers: this.buildHeaders(opts, false),
      signal: opts?.signal,
    });
    if (!res.ok) await this.throwForError(res);
    return (await res.json()) as AdminTenantsResponse;
  }

  private async postProxy<T>(
    route: string,
    payload: Record<string, unknown>,
    opts?: RequestCallOptions,
  ): Promise<ProxyCallResult<T>> {
    const res = await this.fetchImpl(`${this.baseUrl}${route}`, {
      method: "POST",
      headers: this.buildHeaders(opts, true),
      body: JSON.stringify(payload),
      signal: opts?.signal,
    });
    if (!res.ok) await this.throwForError(res);
    const data = (await res.json()) as T;
    return {
      status: res.status,
      data,
      meta: extractCtxirMeta(res.headers),
      headers: res.headers,
    };
  }

  chatCompletions<T = Record<string, unknown>>(
    payload: Record<string, unknown>,
    opts?: RequestCallOptions,
  ): Promise<ProxyCallResult<T>> {
    return this.postProxy<T>("/v1/chat/completions", payload, opts);
  }

  responses<T = Record<string, unknown>>(
    payload: Record<string, unknown>,
    opts?: RequestCallOptions,
  ): Promise<ProxyCallResult<T>> {
    return this.postProxy<T>("/v1/responses", payload, opts);
  }

  messages<T = Record<string, unknown>>(
    payload: Record<string, unknown>,
    opts?: RequestCallOptions,
  ): Promise<ProxyCallResult<T>> {
    return this.postProxy<T>("/v1/messages", payload, opts);
  }

  /** Incrementally yield SSE `data:` payloads from `/v1/chat/completions` (`stream: true`). */
  async *streamChatCompletions(
    payload: Record<string, unknown>,
    opts?: RequestCallOptions,
  ): AsyncGenerator<string, CtxirResponseMeta, void> {
    const res = await this.fetchImpl(`${this.baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: this.buildHeaders(opts, true),
      body: JSON.stringify({ ...payload, stream: true }),
      signal: opts?.signal,
    });
    if (!res.ok) await this.throwForError(res);
    const meta = extractCtxirMeta(res.headers);
    if (!res.body) return meta;

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let nl = buffer.indexOf("\n");
        while (nl !== -1) {
          const line = buffer.slice(0, nl).trim();
          buffer = buffer.slice(nl + 1);
          if (line.startsWith("data:")) {
            const data = line.slice(5).trim();
            if (data === "[DONE]") return meta;
            if (data.length > 0) yield data;
          }
          nl = buffer.indexOf("\n");
        }
      }
    } finally {
      reader.releaseLock();
    }
    return meta;
  }

  /**
   * Drop-in `fetch` adapter for official OpenAI / Anthropic JS SDKs.
   * Injects `X-Ctxir-Api-Key` & `X-Ctxir-Tenant` without overwriting the SDK's upstream
   * `Authorization` or `x-api-key` headers, and invokes `onMeta` with live cache/quota headers.
   */
  createSdkFetch(opts?: SdkFetchOptions): FetchLike {
    return async (input, init) => {
      const merged = new Headers(init?.headers);
      if (this.proxyApiKey && !merged.has("X-Ctxir-Api-Key")) {
        merged.set("X-Ctxir-Api-Key", this.proxyApiKey);
      }
      const tenant = opts?.tenant ?? this.defaultTenant;
      if (tenant && !merged.has("X-Ctxir-Tenant")) {
        merged.set("X-Ctxir-Tenant", tenant);
      }
      const res = await this.fetchImpl(input, { ...init, headers: merged });
      if (opts?.onMeta) {
        opts.onMeta(extractCtxirMeta(res.headers), res);
      }
      return res;
    };
  }
}
