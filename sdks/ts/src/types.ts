export type FetchLike = (
  input: string | URL | Request,
  init?: RequestInit,
) => Promise<Response>;

export interface CtxirClientOptions {
  /** Base URL of the running `ctxir proxy` or `ctxir-proxy` instance (default: `http://127.0.0.1:8787`). */
  baseUrl?: string;
  /** Optional inbound proxy authentication key (`X-Ctxir-Api-Key`). */
  proxyApiKey?: string;
  /** Optional tenant identifier (`X-Ctxir-Tenant`) for rate limiting and daily token metering. */
  tenant?: string;
  /** Optional upstream LLM provider bearer token (`Authorization: Bearer ...`). */
  upstreamApiKey?: string;
  /** Optional custom `fetch` implementation (defaults to `globalThis.fetch`). */
  fetch?: FetchLike;
}

export interface HealthResponse {
  status: "ok";
  version: string;
  engine: "rust-native" | "python-stdlib" | string;
  tls_enabled: boolean;
  custom_ca_loaded?: boolean;
  otlp_enabled?: boolean;
  proxy_auth_enabled?: boolean;
  cors_enabled?: boolean;
  policy_loaded?: boolean;
  policy_watch_enabled?: boolean;
  state_file_enabled?: boolean;
  audit_log_enabled?: boolean;
  webhook_enabled?: boolean;
  pricing_profile?: "vllm" | "openai" | "anthropic" | string;
  rate_limit_rpm?: number;
  tenant_daily_tokens?: number;
  tenant_daily_budget_usd?: number;
  upstream: string;
  upstreams: string[];
  replica_health: Record<string, boolean>;
}

export interface RecentEvent {
  protocol: string;
  path: string;
  replica?: string;
  auto_healed: boolean;
  extracted_count: number;
  stable_prefix_hash: string | null;
  simulated_cache_hit_ratio: number;
}

export interface MetricsSnapshot {
  requests_total: number;
  healed_requests: number;
  passthrough_requests: number;
  error_requests: number;
  volatile_lines_extracted: number;
  failover_events: number;
  rate_limited_requests?: number;
  unauthorized_requests?: number;
  quota_exceeded_requests?: number;
  budget_exceeded_requests?: number;
  policy_denied_requests?: number;
  policy_reloads?: number;
  policy_reload_errors?: number;
  otlp_spans_exported?: number;
  otlp_export_errors?: number;
  webhooks_delivered?: number;
  webhook_errors?: number;
  audit_events_written?: number;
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
  spillover_requests_total?: number;
  avg_ttft_ms?: number;
  unique_stable_prefixes: number;
  requests_by_protocol: Record<string, number>;
  requests_by_replica: Record<string, number>;
  replica_health: Record<string, boolean>;
  tenant_tokens_today?: Record<string, number>;
  tenant_cost_usd_today?: Record<string, number>;
  tenant_savings_usd_today?: Record<string, number>;
  total_estimated_cost_usd_today?: number;
  total_estimated_savings_usd_today?: number;
  last_stable_prefix_hash: string | null;
  recent_events: RecentEvent[];
}

export type InspectRoutePath =
  | "/v1/chat/completions"
  | "/api/chat"
  | "/v1/responses"
  | "/v1/messages";

export interface InspectResponse {
  path: string;
  provider: string;
  auto_healed: boolean;
  extracted_volatile_lines: string[];
  stable_prefix_hash: string | null;
  extra_upstream_headers: Record<string, string>;
  healed_payload: Record<string, unknown>;
}

export interface RateLimitMeta {
  limit: number;
  remaining: number;
}

export interface TenantQuotaMeta {
  used: number;
  remaining: number;
  limit: number;
}

export interface TenantBudgetMeta {
  usedUsd: number;
  remainingUsd: number;
  limitUsd: number;
}

export interface CtxirResponseMeta {
  autoHealed: boolean;
  extractedCount: number;
  stablePrefixHash: string | null;
  affinityKey: string | null;
  targetReplica: string | null;
  simCacheHit: number | null;
  estimatedCostUsd: number | null;
  estimatedSavingsUsd: number | null;
  upstreamPromptTokens?: number | null;
  upstreamCachedTokens?: number | null;
  diffHealedLines?: number;
  compactedTools?: number;
  queueReordered?: boolean;
  spilloverReason?: string | null;
  rateLimit: RateLimitMeta | null;
  tenantQuota: TenantQuotaMeta | null;
  tenantBudget: TenantBudgetMeta | null;
}

export interface RequestCallOptions {
  tenant?: string;
  headers?: Record<string, string>;
  signal?: AbortSignal;
}

export interface ProxyCallResult<T = Record<string, unknown>> {
  status: number;
  data: T;
  meta: CtxirResponseMeta;
  headers: Headers;
}

export interface SdkFetchOptions {
  tenant?: string;
  onMeta?: (meta: CtxirResponseMeta, response: Response) => void;
}

export interface PolicyReloadResponse {
  reloaded: boolean;
  tenants_count?: number;
  reload_count?: number;
  error?: string;
}

export interface ModelPricingOverride {
  input_per_million_usd: number;
  cached_input_per_million_usd: number;
  cache_write_per_million_usd: number;
}

export interface TenantPolicyTier {
  rpm: number | null;
  burst: number | null;
  daily_tokens: number | null;
  daily_budget_usd?: number | null;
  allowed_models: string[] | null;
}

export interface AdminPolicyResponse {
  policy_loaded: boolean;
  policy_watch_enabled: boolean;
  pricing_profile?: string;
  policy_reloads: number;
  policy_reload_errors: number;
  global_defaults: {
    rpm: number;
    burst: number;
    daily_tokens: number;
    daily_budget_usd?: number;
  };
  default: TenantPolicyTier | null;
  tenants: Record<string, TenantPolicyTier>;
  model_pricing?: Record<string, ModelPricingOverride>;
}

export interface TenantGovernanceStatus {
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

export interface AdminTenantsResponse {
  utc_day_epoch: number;
  state_file_enabled: boolean;
  tenant_count: number;
  total_estimated_cost_usd_today?: number;
  total_estimated_savings_usd_today?: number;
  tenants: TenantGovernanceStatus[];
}

export type WebhookEventName =
  | "quota_exceeded"
  | "budget_exceeded"
  | "rate_limited"
  | "policy_denied"
  | "replica_failover"
  | "policy_reloaded";

export interface WebhookEventPayload<T = Record<string, unknown>> {
  event: WebhookEventName | string;
  timestamp_unix_ms: number;
  service: string;
  version: string;
  data: T;
}
