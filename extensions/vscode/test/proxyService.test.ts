import assert from "node:assert/strict";
import http from "node:http";
import test from "node:test";
import {
  CtxirProxyService,
  buildInspectRequest,
  formatInspectReport,
  formatStatusBarText,
} from "../src/proxyService.ts";

test("buildInspectRequest detects OpenAI Chat, Responses, Anthropic, and plain-text prompts", () => {
  const chat = buildInspectRequest(JSON.stringify({ model: "gpt-4o", messages: [{ role: "user", content: "hi" }] }));
  assert.equal(chat.path, "/v1/chat/completions");

  const resp = buildInspectRequest(JSON.stringify({ model: "gpt-5-mini", instructions: "Rules", input: "Hi" }));
  assert.equal(resp.path, "/v1/responses");

  const ant = buildInspectRequest(
    JSON.stringify({ model: "claude-sonnet-4-5", system: "Rules", messages: [{ role: "user", content: "hi" }] }),
  );
  assert.equal(ant.path, "/v1/messages");

  const plain = buildInspectRequest("You are an SRE bot.\nrequest_id: req-123");
  assert.equal(plain.path, "/v1/chat/completions");
  const msgs = plain.body.messages as Array<{ role: string; content: string }>;
  assert.equal(msgs[0]?.role, "system");
  assert.ok(msgs[0]?.content.includes("request_id: req-123"));
});

test("formatStatusBarText and formatInspectReport produce crisp developer summaries", () => {
  assert.equal(formatStatusBarText({ online: false }), "$(debug-disconnect) ctxir offline");

  const onlineText = formatStatusBarText({
    online: true,
    metrics: {
      requests_total: 10,
      healed_requests: 8,
      volatile_lines_extracted: 12,
      avg_simulated_cache_hit_ratio: 0.942,
      unique_stable_prefixes: 2,
      failover_events: 0,
      error_requests: 0,
      total_estimated_savings_usd_today: 0.0042,
    },
  });
  assert.equal(onlineText, "$(flame) ctxir 94.2% · $0.0042 saved");

  const ttftText = formatStatusBarText({
    online: true,
    metrics: {
      requests_total: 10,
      healed_requests: 8,
      volatile_lines_extracted: 12,
      avg_simulated_cache_hit_ratio: 0.942,
      real_upstream_cache_hit_ratio: 0.915,
      avg_ttft_ms: 48.2,
      unique_stable_prefixes: 2,
      failover_events: 0,
      error_requests: 0,
      real_upstream_savings_usd_today: 0.0125,
    },
  });
  assert.equal(ttftText, "$(flame) ctxir 91.5% real · $0.0125 saved · 48ms");

  const md = formatInspectReport({
    path: "/v1/chat/completions",
    provider: "openai",
    auto_healed: true,
    extracted_volatile_lines: ["request_id: req-99"],
    compacted_tools_count: 2,
    compacted_chars_saved: 3400,
    stable_prefix_hash: "abc123456789",
    extra_upstream_headers: {},
    healed_payload: { model: "gpt-4o", messages: [] },
  });
  assert.ok(md.includes("request_id: req-99"));
  assert.ok(md.includes("abc123456789"));
  assert.ok(md.includes("`2` (`3400` chars saved)"));
});

test("CtxirProxyService fetches snapshot, inspects selection, and triggers policy reload", async () => {
  const srv = http.createServer(async (req, res) => {
    const chunks: Buffer[] = [];
    for await (const c of req) chunks.push(Buffer.from(c));
    if (req.url === "/health") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          status: "ok",
          version: "1.12.0",
          engine: "rust-native",
          pricing_profile: "anthropic",
          upstream: "https://api.anthropic.com",
          replica_health: { "https://api.anthropic.com": true },
        }),
      );
      return;
    }
    if (req.url === "/metrics") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          requests_total: 4,
          healed_requests: 4,
          volatile_lines_extracted: 4,
          avg_simulated_cache_hit_ratio: 0.9,
          unique_stable_prefixes: 1,
          failover_events: 0,
          error_requests: 0,
          total_estimated_cost_usd_today: 0.01,
          total_estimated_savings_usd_today: 0.025,
        }),
      );
      return;
    }
    if (req.url === "/admin/tenants") {
      if (req.headers["x-ctxir-api-key"] !== "vs-secret") {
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
          tenants: [
            {
              tenant: "acme",
              tokens_used_today: 200,
              daily_tokens_limit: 5000,
              tokens_remaining_today: 4800,
              quota_utilization_ratio: 0.04,
              estimated_cost_usd_today: 0.01,
              estimated_savings_usd_today: 0.025,
              rpm_limit: 120,
              burst_limit: 20,
              allowed_models: [],
            },
          ],
        }),
      );
      return;
    }
    if (req.method === "POST" && req.url === "/ui/inspect") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          path: "/v1/chat/completions",
          provider: "openai",
          auto_healed: true,
          extracted_volatile_lines: ["request_id: req-7"],
          stable_prefix_hash: "hash-vs-1",
          extra_upstream_headers: {},
          healed_payload: {},
        }),
      );
      return;
    }
    if (req.method === "POST" && req.url === "/admin/policy/reload") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ reloaded: true, tenants_count: 1, reload_count: 2 }));
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((resolve) => srv.listen(0, "127.0.0.1", () => resolve()));
  const addr = srv.address();
  assert.ok(addr && typeof addr === "object");
  const svc = new CtxirProxyService(`http://127.0.0.1:${addr.port}`);

  try {
    const unauthSnap = await svc.fetchSnapshot();
    assert.equal(unauthSnap.online, true);
    assert.equal(unauthSnap.tenantsAuthRequired, true);

    const authSnap = await svc.fetchSnapshot("vs-secret");
    assert.equal(authSnap.online, true);
    assert.equal(authSnap.tenants?.tenant_count, 1);
    assert.equal(formatStatusBarText(authSnap), "$(flame) ctxir 90.0% · $0.0250 saved");

    const inspected = await svc.inspectText("Rules.\nrequest_id: req-7", "vs-secret");
    assert.equal(inspected.auto_healed, true);

    const reloaded = await svc.reloadPolicy("vs-secret");
    assert.equal(reloaded.reloaded, true);
    assert.equal(reloaded.reload_count, 2);
  } finally {
    await new Promise<void>((resolve) => srv.close(() => resolve()));
  }
});
