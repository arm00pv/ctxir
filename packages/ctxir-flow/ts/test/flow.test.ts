import assert from "node:assert/strict";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import http from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import {
  BudgetExceededError,
  CacheGateError,
  Flow,
  HybridModel,
  MockModel,
  Model,
  fingerprintTools,
} from "../src/index.ts";

test("fingerprintTools is invariant to registration & schema key ordering", () => {
  const t1 = {
    name: "zeta",
    description: "Z",
    parameters: { type: "object", properties: { b: { type: "string" }, a: { type: "number" } } },
    execute: () => "z",
  };
  const t2 = {
    name: "alpha",
    description: "A",
    parameters: { properties: { a: { type: "number" }, b: { type: "string" } }, type: "object" },
    execute: () => "a",
  };
  assert.equal(fingerprintTools([t1, t2]), fingerprintTools([t2, t1]));
});

test("Flow sequential run preserves root prefix, retries typed output, and enforces tool budget", async () => {
  const shared = Array.from({ length: 45 }, (_, i) => `Policy ${i}: deterministic prefix hashing.`).join("\n");
  const mock = new MockModel({
    responses: [
      {
        text: "",
        model: "mock",
        provider: "mock",
        toolCalls: [{ id: "tc_1", name: "lookup_owner", arguments: '{"svc":"auth"}' }],
        promptTokens: 600,
        cachedTokens: 0,
        completionTokens: 10,
        latencyMs: 2,
        ttftMs: 1,
        spilloverReason: null,
      },
      "not valid json",
      '```json\n{"approved": true, "risk": 10}\n```',
      "Release note: auth rate limiter approved.",
    ],
  });

  const flow = new Flow({ name: "ts-review", sharedContext: shared, model: mock });
  flow
    .tool({
      name: "lookup_owner",
      description: "Lookup service owner",
      parameters: { type: "object", properties: { svc: { type: "string" } }, required: ["svc"] },
      execute: (args) => `owner:${String(args.svc)}`,
    })
    .agent({
      name: "auditor",
      instructions: "Return JSON verdict",
      parseOutput: (txt) => {
        const parsed = JSON.parse(txt) as { approved: boolean; risk: number };
        if (typeof parsed.approved !== "boolean") throw new Error("missing approved");
        return parsed;
      },
    })
    .agent({
      name: "writer",
      instructions: "Write changelog",
    });

  const res = await flow.run("Add rate limiting");
  assert.equal(res.rootPrefixPreserved, true);
  assert.ok(res.avgWarmSimCacheHitRatio > 0.75);
  assert.equal(res.steps[0]!.toolCallsExecuted, 1);
  assert.equal(res.steps[0]!.retries, 1);
  assert.deepEqual(res.outputOf("auditor"), { approved: true, risk: 10 });
  assert.equal(res.finalText, "Release note: auth rate limiter approved.");
  res.assertCacheBudget({ minWarmHitRatio: 0.75 });
  assert.throws(() => res.assertCacheBudget({ minWarmHitRatio: 0.9999 }), CacheGateError);

  const dir = await mkdtemp(join(tmpdir(), "ctxir-flow-ts-"));
  try {
    const traceFile = join(dir, "run.ctxir-trace.json");
    await res.saveTrace(traceFile);
    const trace = JSON.parse(await readFile(traceFile, "utf8")) as Record<string, unknown>;
    assert.equal(trace.schema, "ctxir-flow.trace.v1");
    assert.equal(trace.root_prefix_preserved, true);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test("Flow runParallel preserves deterministic ordering and maxCostUsd guard", async () => {
  const flow = new Flow({
    name: "parallel",
    sharedContext: "Shared root context ".repeat(50),
    model: new MockModel({ responses: ["sec-ok", "perf-ok"] }),
  });
  flow
    .agent({ name: "sec", instructions: "Audit sec" })
    .agent({ name: "perf", instructions: "Audit perf" });

  const res = await flow.runParallel("Check PR");
  assert.equal(res.rootPrefixPreserved, true);
  assert.deepEqual(
    res.steps.map((s) => s.agent),
    ["sec", "perf"],
  );

  const tight = new Flow({
    name: "tight",
    sharedContext: "Big prompt ".repeat(200),
    model: new MockModel({ responses: ["ok"] }),
    maxCostUsd: 0.000001,
  });
  tight.agent({ name: "a", instructions: "go" });
  await assert.rejects(() => tight.run("spend"), BudgetExceededError);
});

test("HybridModel spills on context_overflow and upstream_error", async () => {
  const local = new MockModel({ responses: ["local-ok"], model: "lfm3:latest" });
  const cloud = new MockModel({ responses: ["cloud-overflow", "cloud-fallback"], model: "deepseek-cloud" });
  const hybrid = new HybridModel({ local, cloud, spilloverAboveTokens: 80 });

  const r1 = await hybrid.complete([{ role: "user", content: "short hi" }]);
  assert.equal(r1.model, "lfm3:latest");
  assert.equal(r1.spilloverReason, null);

  const r2 = await hybrid.complete([{ role: "user", content: "word ".repeat(200) }]);
  assert.equal(r2.model, "deepseek-cloud");
  assert.equal(r2.spilloverReason, "context_overflow");

  const broken = new HybridModel({
    local: new MockModel({
      handler: () => {
        throw new Error("503");
      },
    }),
    cloud,
    spilloverAboveTokens: 5000,
  });
  const r3 = await broken.complete([{ role: "user", content: "small" }]);
  assert.equal(r3.model, "deepseek-cloud");
  assert.equal(r3.spilloverReason, "upstream_error");
});

test("mountMcpHttp canonicalizes tools, invokes tools/call, and flow.stream parses real SSE", async () => {
  const mcpServer = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c as Buffer));
    req.on("end", () => {
      const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
      const id = body.id;
      const method = body.method;
      let result: unknown = {};
      if (method === "initialize") result = { protocolVersion: "2024-11-05" };
      else if (method === "tools/list") {
        result = {
          tools: [
            { name: "z_tool", description: "Z", inputSchema: { type: "object", properties: { q: { type: "string" } } } },
            { name: "a_tool", description: "A", inputSchema: { type: "object", properties: {} } },
          ],
        };
      } else if (method === "tools/call") {
        const params = (body.params ?? {}) as Record<string, unknown>;
        const args = (params.arguments ?? {}) as Record<string, unknown>;
        result = { content: [{ type: "text", text: `mcp_out:${String(args.q ?? "")}` }] };
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ jsonrpc: "2.0", id, result }));
    });
  });

  const sseServer = http.createServer((_req, res) => {
    res.writeHead(200, { "Content-Type": "text/event-stream" });
    res.write('data: {"model":"gpt-stream","choices":[{"delta":{"content":"Hello "}}]}\n\n');
    res.write('data: {"model":"gpt-stream","choices":[{"delta":{"content":"stream!"}}]}\n\n');
    res.write(
      'data: {"model":"gpt-stream","choices":[],"usage":{"prompt_tokens":1000,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":900}}}\n\n',
    );
    res.write("data: [DONE]\n\n");
    res.end();
  });

  await new Promise<void>((resolve) => mcpServer.listen(0, "127.0.0.1", resolve));
  await new Promise<void>((resolve) => sseServer.listen(0, "127.0.0.1", resolve));
  try {
    const mcpPort = (mcpServer.address() as { port: number }).port;
    const ssePort = (sseServer.address() as { port: number }).port;

    const mock = new MockModel({
      responses: [
        {
          text: "",
          model: "mock",
          provider: "mock",
          toolCalls: [{ id: "tc_mcp", name: "z_tool", arguments: '{"q":"ping"}' }],
          promptTokens: 50,
          cachedTokens: 0,
          completionTokens: 5,
          latencyMs: 1,
          ttftMs: 1,
          spilloverReason: null,
        },
        "Verified ping",
      ],
    });
    const mcpFlow = new Flow({ name: "mcp-ts", sharedContext: "Shared MCP", model: mock });
    const mounted = await mcpFlow.mountMcpHttp(`http://127.0.0.1:${mcpPort}/mcp`, { serverName: "ops" });
    assert.deepEqual(mounted.toolNames, ["a_tool", "z_tool"]);
    mcpFlow.agent({ name: "worker", instructions: "Use MCP tool" });
    const mcpRes = await mcpFlow.run("Check ping");
    assert.equal(mcpRes.finalText, "Verified ping");
    assert.equal(mock.calls[1]!.messages.find((m) => m.role === "tool")?.content, "mcp_out:ping");

    const streamFlow = new Flow({
      name: "sse-ts",
      sharedContext: "Stream invariant ".repeat(60),
      model: Model.openai("gpt-stream", { baseUrl: `http://127.0.0.1:${ssePort}`, apiKey: "k" }),
    });
    streamFlow
      .agent({ name: "s1", instructions: "first" })
      .agent({ name: "s2", instructions: "second" });

    let tokens = "";
    let finalRes: unknown = null;
    for await (const evt of streamFlow.stream("go")) {
      if (evt.kind === "token" && evt.agent === "s1") tokens += evt.text ?? "";
      if (evt.kind === "flow_done") finalRes = evt.result;
    }
    assert.equal(tokens, "Hello stream!");
    assert.ok(finalRes !== null);
    const typedRes = finalRes as { steps: Array<{ ttftMs: number | null; realCacheHitRatio: number | null }> };
    assert.ok(typedRes.steps[0]!.ttftMs !== null && typedRes.steps[0]!.ttftMs >= 0);
    assert.equal(typedRes.steps[1]!.realCacheHitRatio, 0.9);
  } finally {
    mcpServer.close();
    sseServer.close();
  }
});
