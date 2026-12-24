import assert from "node:assert/strict";
import http from "node:http";
import test from "node:test";
import {
  CtxirClient,
  CtxirHttpError,
  extractCtxirMeta,
  verifyWebhookSignature,
} from "../src/index.ts";

test("CtxirClient calls health, openapi, inspect, chatCompletions, SSE stream, and SDK fetch", async () => {
  const seenHeaders: Array<http.IncomingHttpHeaders> = [];

  const srv = http.createServer(async (req, res) => {
    seenHeaders.push(req.headers);
    const chunks: Buffer[] = [];
    for await (const c of req) chunks.push(Buffer.from(c));
    const rawBody = Buffer.concat(chunks).toString("utf8");

    if (req.method === "GET" && req.url === "/health") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          status: "ok",
          version: "1.12.0",
          engine: "rust-native",
          tls_enabled: true,
          cors_enabled: true,
          policy_loaded: true,
          policy_watch_enabled: true,
          state_file_enabled: true,
          audit_log_enabled: true,
          webhook_enabled: true,
          pricing_profile: "anthropic",
          upstream: "http://127.0.0.1:11434",
          upstreams: ["http://127.0.0.1:11434"],
          replica_health: { "http://127.0.0.1:11434": true },
        }),
      );
      return;
    }

    if (req.method === "GET" && req.url === "/openapi.json") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ openapi: "3.1.0", paths: { "/v1/chat/completions": {} } }));
      return;
    }

    if (req.method === "GET" && req.url === "/admin/policy") {
      if (req.headers["x-ctxir-api-key"] !== "secret-key-1") {
        res.writeHead(401, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "unauthorized" }));
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          policy_loaded: true,
          policy_watch_enabled: true,
          policy_reloads: 1,
          policy_reload_errors: 0,
          global_defaults: { rpm: 0, burst: 0, daily_tokens: 0 },
          default: { rpm: 60, burst: 10, daily_tokens: 1000, allowed_models: ["gpt-4o-mini"] },
          tenants: { acme: { rpm: 600, burst: null, daily_tokens: 50000, allowed_models: [] } },
          model_pricing: {
            "gpt-4o-mini": {
              input_per_million_usd: 0.15,
              cached_input_per_million_usd: 0.015,
              cache_write_per_million_usd: 0.15,
            },
          },
        }),
      );
      return;
    }

    if (req.method === "GET" && req.url === "/admin/tenants") {
      if (req.headers["x-ctxir-api-key"] !== "secret-key-1") {
        res.writeHead(401, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "unauthorized" }));
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          utc_day_epoch: 20810,
          state_file_enabled: true,
          tenant_count: 1,
          total_estimated_cost_usd_today: 0.00012,
          total_estimated_savings_usd_today: 0.000095,
          tenants: [
            {
              tenant: "acme",
              tokens_used_today: 40,
              daily_tokens_limit: 50000,
              tokens_remaining_today: 49960,
              quota_utilization_ratio: 0.0008,
              estimated_cost_usd_today: 0.00012,
              estimated_savings_usd_today: 0.000095,
              rpm_limit: 600,
              burst_limit: 10,
              allowed_models: [],
            },
          ],
        }),
      );
      return;
    }

    if (req.method === "POST" && req.url === "/admin/policy/reload") {
      if (req.headers["x-ctxir-api-key"] !== "secret-key-1") {
        res.writeHead(401, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "unauthorized" }));
        return;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ reloaded: true, tenants_count: 3, reload_count: 1 }));
      return;
    }

    if (req.method === "POST" && req.url === "/ui/inspect") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          path: "/v1/chat/completions",
          provider: "openai",
          auto_healed: true,
          extracted_volatile_lines: ["request_id: req-1"],
          stable_prefix_hash: "abcdef123456",
          extra_upstream_headers: {},
          healed_payload: {},
        }),
      );
      return;
    }

    if (req.method === "POST" && req.url === "/v1/chat/completions") {
      if (req.headers["x-ctxir-api-key"] !== "secret-key-1") {
        res.writeHead(401, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "unauthorized" }));
        return;
      }
      const parsed = JSON.parse(rawBody) as {
        stream?: boolean;
        triggerQuota?: boolean;
        triggerBudget?: boolean;
        triggerPolicyDeny?: boolean;
      };
      if (parsed.triggerBudget) {
        res.writeHead(429, {
          "Content-Type": "application/json",
          "Retry-After": "90",
        });
        res.end(JSON.stringify({ error: "tenant daily USD budget exceeded" }));
        return;
      }
      if (parsed.triggerPolicyDeny) {
        res.writeHead(403, { "Content-Type": "application/json" });
        res.end(
          JSON.stringify({
            error: "model not allowed for tenant policy",
            tenant: "acme",
            model: "gpt-4o",
            allowed_models: ["gpt-4o-mini"],
          }),
        );
        return;
      }
      if (parsed.triggerQuota) {
        res.writeHead(429, {
          "Content-Type": "application/json",
          "Retry-After": "120",
        });
        res.end(JSON.stringify({ error: "tenant daily token quota exceeded" }));
        return;
      }
      const commonHeaders = {
        "X-Ctxir-Auto-Healed": "true",
        "X-Ctxir-Extracted-Count": "2",
        "X-Ctxir-Stable-Prefix-Hash": "hash-abc",
        "X-Ctxir-Affinity-Key": "aff-xyz",
        "X-Ctxir-Target-Replica": "http://gpu-1:8000",
        "X-Ctxir-Sim-Cache-Hit": "0.9500",
        "X-Ctxir-Est-Cost-Usd": "0.000120",
        "X-Ctxir-Est-Savings-Usd": "0.000095",
        "X-RateLimit-Limit": "60",
        "X-RateLimit-Remaining": "59",
        "X-Ctxir-Tenant-Tokens-Used": "40",
        "X-Ctxir-Tenant-Tokens-Remaining": "960",
        "X-Ctxir-Tenant-Tokens-Limit": "1000",
        "X-Ctxir-Tenant-Budget-Used-Usd": "0.000120",
        "X-Ctxir-Tenant-Budget-Remaining-Usd": "4.999880",
        "X-Ctxir-Tenant-Budget-Limit-Usd": "5.000000",
      };
      if (parsed.stream) {
        res.writeHead(200, { ...commonHeaders, "Content-Type": "text/event-stream" });
        res.write('data: {"delta":"hel"}\n\n');
        res.write('data: {"delta":"lo"}\n\n');
        res.write("data: [DONE]\n\n");
        res.end();
        return;
      }
      res.writeHead(200, { ...commonHeaders, "Content-Type": "application/json" });
      res.end(JSON.stringify({ id: "chat-1", ok: true }));
      return;
    }

    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((resolve) => srv.listen(0, "127.0.0.1", () => resolve()));
  const addr = srv.address();
  assert.ok(addr && typeof addr === "object");
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  try {
    const client = new CtxirClient({
      baseUrl,
      proxyApiKey: "secret-key-1",
      tenant: "acme",
      upstreamApiKey: "sk-upstream-99",
    });

    const health = await client.health();
    assert.equal(health.version, "1.12.0");
    assert.equal(health.pricing_profile, "anthropic");
    assert.equal(health.audit_log_enabled, true);
    assert.equal(health.cors_enabled, true);
    assert.equal(health.policy_loaded, true);
    assert.equal(health.policy_watch_enabled, true);
    assert.equal(health.state_file_enabled, true);
    assert.equal(health.webhook_enabled, true);

    const pol = await client.getPolicy();
    assert.equal(pol.policy_loaded, true);
    assert.equal(pol.tenants.acme?.daily_tokens, 50000);
    assert.equal(pol.model_pricing?.["gpt-4o-mini"]?.input_per_million_usd, 0.15);

    const tenants = await client.getTenants();
    assert.equal(tenants.tenant_count, 1);
    assert.equal(tenants.total_estimated_cost_usd_today, 0.00012);
    assert.equal(tenants.total_estimated_savings_usd_today, 0.000095);
    assert.equal(tenants.tenants[0]?.tenant, "acme");
    assert.equal(tenants.tenants[0]?.tokens_used_today, 40);
    assert.equal(tenants.tenants[0]?.estimated_savings_usd_today, 0.000095);

    const reloaded = await client.reloadPolicy();
    assert.equal(reloaded.reloaded, true);
    assert.equal(reloaded.tenants_count, 3);
    assert.equal(reloaded.reload_count, 1);

    const spec = await client.openApi();
    assert.equal(spec.openapi, "3.1.0");

    const inspected = await client.inspect({ model: "gpt-4o", messages: [] });
    assert.equal(inspected.auto_healed, true);
    assert.equal(inspected.stable_prefix_hash, "abcdef123456");

    const res = await client.chatCompletions<{ id: string; ok: boolean }>({
      model: "gpt-4o",
      messages: [{ role: "user", content: "hi" }],
    });
    assert.equal(res.data.id, "chat-1");
    assert.equal(res.meta.autoHealed, true);
    assert.equal(res.meta.extractedCount, 2);
    assert.equal(res.meta.targetReplica, "http://gpu-1:8000");
    assert.equal(res.meta.simCacheHit, 0.95);
    assert.equal(res.meta.estimatedCostUsd, 0.00012);
    assert.equal(res.meta.estimatedSavingsUsd, 0.000095);
    assert.deepEqual(res.meta.rateLimit, { limit: 60, remaining: 59 });
    assert.deepEqual(res.meta.tenantQuota, { used: 40, remaining: 960, limit: 1000 });
    assert.deepEqual(res.meta.tenantBudget, { usedUsd: 0.00012, remainingUsd: 4.99988, limitUsd: 5 });

    // SSE stream yields incremental chunks
    const events: string[] = [];
    for await (const chunk of client.streamChatCompletions({ model: "gpt-4o", messages: [] })) {
      events.push(chunk);
    }
    assert.deepEqual(events, ['{"delta":"hel"}', '{"delta":"lo"}']);

    // Drop-in SDK fetch adapter preserves upstream Authorization & reports meta callback
    let callbackHit = false;
    const sdkFetch = client.createSdkFetch({
      tenant: "sdk-tenant",
      onMeta: (m) => {
        callbackHit = m.autoHealed && m.tenantQuota?.limit === 1000;
      },
    });
    const sdkRes = await sdkFetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: "Bearer sk-real-openai",
      },
      body: JSON.stringify({ model: "gpt-4o", messages: [] }),
    });
    assert.equal(sdkRes.status, 200);
    assert.equal(callbackHit, true);
    const lastHdrs = seenHeaders[seenHeaders.length - 1];
    assert.equal(lastHdrs?.["x-ctxir-api-key"], "secret-key-1");
    assert.equal(lastHdrs?.["x-ctxir-tenant"], "sdk-tenant");
    assert.equal(lastHdrs?.authorization, "Bearer sk-real-openai");

    // Typed CtxirHttpError flags policy denied (HTTP 403)
    await assert.rejects(
      () => client.chatCompletions({ triggerPolicyDeny: true }),
      (err: unknown) => {
        assert.ok(err instanceof CtxirHttpError);
        assert.equal(err.status, 403);
        assert.equal(err.isPolicyDenied, true);
        return true;
      },
    );

    // Typed CtxirHttpError flags daily USD budget exceeded (HTTP 429)
    await assert.rejects(
      () => client.chatCompletions({ triggerBudget: true }),
      (err: unknown) => {
        assert.ok(err instanceof CtxirHttpError);
        assert.equal(err.status, 429);
        assert.equal(err.isBudgetExceeded, true);
        assert.equal(err.isQuotaExceeded, false);
        assert.equal(err.isRateLimited, false);
        assert.equal(err.retryAfterSeconds, 90);
        return true;
      },
    );

    // Typed CtxirHttpError flags quota exceeded + Retry-After
    await assert.rejects(
      () => client.chatCompletions({ triggerQuota: true }),
      (err: unknown) => {
        assert.ok(err instanceof CtxirHttpError);
        assert.equal(err.status, 429);
        assert.equal(err.isQuotaExceeded, true);
        assert.equal(err.retryAfterSeconds, 120);
        return true;
      },
    );

    // extractCtxirMeta handles empty headers gracefully
    const empty = extractCtxirMeta(new Headers());
    assert.equal(empty.autoHealed, false);
    assert.equal(empty.rateLimit, null);
    assert.equal(empty.tenantQuota, null);
  } finally {
    await new Promise<void>((resolve) => srv.close(() => resolve()));
  }
});

test("verifyWebhookSignature validates RFC 4231 HMAC-SHA256 signatures and rejects tampering", async () => {
  const valid = await verifyWebhookSignature(
    "what do ya want for nothing?",
    "sha256=5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
    "Jefe",
  );
  assert.equal(valid, true);

  const tamperedBody = await verifyWebhookSignature(
    "what do ya want for something?",
    "sha256=5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
    "Jefe",
  );
  assert.equal(tamperedBody, false);

  const wrongSecret = await verifyWebhookSignature(
    "what do ya want for nothing?",
    "sha256=5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
    "WrongSecret",
  );
  assert.equal(wrongSecret, false);

  const malformed = await verifyWebhookSignature("hello", "sha256=not-hex", "secret");
  assert.equal(malformed, false);
});
