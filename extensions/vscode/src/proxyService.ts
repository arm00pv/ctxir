/**
 * Zero-dependency pure service layer for the ctxir VS Code extension.
 * Communicates directly with a running `ctxir proxy` / `ctxir-proxy` instance via standard `fetch`,
 * keeping UI formatting & payload detection 100% unit-testable outside the VS Code host.
 */

export interface ProxyHealth {
  status: string;
  version: string;
  engine: string;
  tls_enabled?: boolean;
  pricing_profile?: string;
  policy_loaded?: boolean;
  policy_watch_enabled?: boolean;
  state_file_enabled?: boolean;
  audit_log_enabled?: boolean;
  proxy_auth_enabled?: boolean;
  upstream: string;
  upstreams?: string[];
  replica_health?: Record<string, boolean>;
}

export interface ProxyMetrics {
  requests_total: number;
  healed_requests: number;
  volatile_lines_extracted: number;
  avg_simulated_cache_hit_ratio: number;
  upstream_usage_responses?: number;
  upstream_prompt_tokens_total?: number;
  upstream_cached_tokens_total?: number;
  real_upstream_cache_hit_ratio?: number | null;
  real_upstream_cost_usd_today?: number;
  real_upstream_savings_usd_today?: number;
  diff_healed_lines_total?: number;
  compacted_tool_outputs_total?: number;
  compacted_chars_saved_total?: number;
  prefix_queue_reordered_total?: number;
  avg_ttft_ms?: number;
  unique_stable_prefixes: number;
  failover_events: number;
  error_requests: number;
  policy_denied_requests?: number;
  quota_exceeded_requests?: number;
  budget_exceeded_requests?: number;
  rate_limited_requests?: number;
  total_estimated_cost_usd_today?: number;
  total_estimated_savings_usd_today?: number;
  replica_health?: Record<string, boolean>;
}

export interface TenantStatus {
  tenant: string;
  tokens_used_today: number;
  daily_tokens_limit: number;
  tokens_remaining_today: number | null;
  quota_utilization_ratio: number | null;
  estimated_cost_usd_today?: number;
  estimated_savings_usd_today?: number;
  daily_budget_usd_limit?: number;
  budget_remaining_usd_today?: number | null;
  budget_utilization_ratio?: number | null;
  rpm_limit: number;
  burst_limit: number;
  allowed_models: string[];
}

export interface AdminTenantsPayload {
  utc_day_epoch: number;
  state_file_enabled: boolean;
  tenant_count: number;
  total_estimated_cost_usd_today?: number;
  total_estimated_savings_usd_today?: number;
  tenants: TenantStatus[];
}

export interface InspectResult {
  path: string;
  provider: string;
  auto_healed: boolean;
  extracted_volatile_lines: string[];
  compacted_tools_count?: number;
  compacted_chars_saved?: number;
  stable_prefix_hash: string | null;
  extra_upstream_headers: Record<string, string>;
  healed_payload: Record<string, unknown>;
}

export interface PolicyReloadResult {
  reloaded: boolean;
  tenants_count?: number;
  reload_count?: number;
  error?: string;
}

export interface DashboardSnapshot {
  online: boolean;
  error?: string;
  health?: ProxyHealth;
  metrics?: ProxyMetrics;
  tenants?: AdminTenantsPayload;
  tenantsAuthRequired?: boolean;
}

export type FetchFn = (input: string, init?: RequestInit) => Promise<Response>;

export class CtxirProxyService {
  private readonly baseUrl: string;
  private readonly fetchFn: FetchFn;

  constructor(baseUrl: string, fetchFn?: FetchFn) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.fetchFn = fetchFn ?? ((input, init) => globalThis.fetch(input, init));
  }

  private headers(apiKey?: string, jsonBody = false): Record<string, string> {
    const out: Record<string, string> = {};
    if (jsonBody) out["Content-Type"] = "application/json";
    if (apiKey && apiKey.trim()) out["X-Ctxir-Api-Key"] = apiKey.trim();
    return out;
  }

  async fetchSnapshot(apiKey?: string): Promise<DashboardSnapshot> {
    try {
      const [hRes, mRes] = await Promise.all([
        this.fetchFn(`${this.baseUrl}/health`, { method: "GET" }),
        this.fetchFn(`${this.baseUrl}/metrics`, { method: "GET" }),
      ]);
      if (!hRes.ok || !mRes.ok) {
        return { online: false, error: `HTTP ${hRes.status}/${mRes.status}` };
      }
      const health = (await hRes.json()) as ProxyHealth;
      const metrics = (await mRes.json()) as ProxyMetrics;

      let tenants: AdminTenantsPayload | undefined;
      let tenantsAuthRequired = false;
      try {
        const tRes = await this.fetchFn(`${this.baseUrl}/admin/tenants`, {
          method: "GET",
          headers: this.headers(apiKey),
        });
        if (tRes.status === 401) {
          tenantsAuthRequired = true;
        } else if (tRes.ok) {
          tenants = (await tRes.json()) as AdminTenantsPayload;
        }
      } catch {
        // Older proxy versions without /admin/tenants degrade gracefully
      }

      return { online: true, health, metrics, tenants, tenantsAuthRequired };
    } catch (err) {
      return { online: false, error: err instanceof Error ? err.message : String(err) };
    }
  }

  async inspectText(rawText: string, apiKey?: string): Promise<InspectResult> {
    const { path, body } = buildInspectRequest(rawText);
    const res = await this.fetchFn(`${this.baseUrl}/ui/inspect`, {
      method: "POST",
      headers: this.headers(apiKey, true),
      body: JSON.stringify({ path, body }),
    });
    const parsed = (await res.json()) as Record<string, unknown>;
    if (!res.ok) {
      const msg = typeof parsed.error === "string" ? parsed.error : `HTTP ${res.status}`;
      throw new Error(msg);
    }
    return parsed as unknown as InspectResult;
  }

  async reloadPolicy(apiKey?: string): Promise<PolicyReloadResult> {
    const res = await this.fetchFn(`${this.baseUrl}/admin/policy/reload`, {
      method: "POST",
      headers: this.headers(apiKey),
    });
    const parsed = (await res.json()) as PolicyReloadResult;
    if (!res.ok) {
      throw new Error(parsed.error || `HTTP ${res.status}`);
    }
    return parsed;
  }
}

/**
 * Convert either raw JSON LLM request text or a plain-text system prompt selection into
 * a `/ui/inspect` `{ path, body }` payload automatically.
 */
export function buildInspectRequest(rawText: string): {
  path: "/v1/chat/completions" | "/v1/responses" | "/v1/messages";
  body: Record<string, unknown>;
} {
  const trimmed = rawText.trim();
  if (trimmed.startsWith("{")) {
    try {
      const parsed: unknown = JSON.parse(trimmed);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        const obj = parsed as Record<string, unknown>;
        if ("input" in obj || "instructions" in obj) {
          return { path: "/v1/responses", body: obj };
        }
        if ("system" in obj && "messages" in obj) {
          return { path: "/v1/messages", body: obj };
        }
        if ("messages" in obj) {
          return { path: "/v1/chat/completions", body: obj };
        }
      }
    } catch {
      // Fall through to plain-text prompt wrapping
    }
  }
  return {
    path: "/v1/chat/completions",
    body: {
      model: "gpt-4o",
      messages: [
        { role: "system", content: trimmed || "You are a helpful assistant." },
        { role: "user", content: "Sample user turn for prefix-cache inspection." },
      ],
    },
  };
}

/** Format compact status bar text from a live proxy snapshot. */
export function formatStatusBarText(snap: DashboardSnapshot): string {
  if (!snap.online || !snap.metrics) {
    return "$(debug-disconnect) ctxir offline";
  }
  const hasReal =
    snap.metrics.real_upstream_cache_hit_ratio !== null &&
    snap.metrics.real_upstream_cache_hit_ratio !== undefined;
  const rawRatio = hasReal
    ? Number(snap.metrics.real_upstream_cache_hit_ratio)
    : Number(snap.metrics.avg_simulated_cache_hit_ratio || 0);
  const hitPct = (Math.max(0, Math.min(1, rawRatio)) * 100).toFixed(1);
  const hitLabel = hasReal ? `${hitPct}% real` : `${hitPct}%`;
  const saved = Number(
    snap.metrics.real_upstream_savings_usd_today || snap.metrics.total_estimated_savings_usd_today || 0,
  );
  const ttft = Number(snap.metrics.avg_ttft_ms || 0);
  const ttftSuffix = ttft > 0 ? ` · ${ttft.toFixed(0)}ms` : "";
  if (saved > 0) {
    return `$(flame) ctxir ${hitLabel} · $${saved.toFixed(4)} saved${ttftSuffix}`;
  }
  return `$(flame) ctxir ${hitLabel} (${snap.metrics.healed_requests} healed)${ttftSuffix}`;
}

/** Render a clean Markdown report for an `/ui/inspect` auto-heal result. */
export function formatInspectReport(result: InspectResult): string {
  const lines: string[] = [
    "# ctxir Prefix-Heal Inspection Report",
    "",
    `- **Route**: \`${result.path}\``,
    `- **Provider**: \`${result.provider}\``,
    `- **Auto-Healed**: \`${result.auto_healed ? "yes" : "no (already cache-safe)"}\``,
    `- **Compacted Tools**: \`${result.compacted_tools_count ?? 0}\` (\`${result.compacted_chars_saved ?? 0}\` chars saved)`,
    `- **Stable Prefix Hash**: \`${result.stable_prefix_hash ?? "none"}\``,
    `- **Extracted Volatile Lines (${result.extracted_volatile_lines.length})**:`,
  ];
  if (result.extracted_volatile_lines.length === 0) {
    lines.push("  - *(none — system prefix had no volatile timestamps/request IDs)*");
  } else {
    for (const line of result.extracted_volatile_lines) {
      lines.push(`  - \`${line}\``);
    }
  }
  lines.push("", "## Healed & Compiled Request Payload", "", "```json");
  lines.push(JSON.stringify(result.healed_payload, null, 2));
  lines.push("```", "");
  return lines.join("\n");
}
