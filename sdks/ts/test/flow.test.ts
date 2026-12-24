import assert from "node:assert/strict";
import http from "node:http";
import test from "node:test";
import { CtxirClient, PrefixFlow } from "../src/index.ts";

test("PrefixFlow executes branching & deterministic parallel fan-out preserving root prefix", async () => {
  const rootPrompt = "You are a deterministic fleet planner. Keep all prefixes stable.";
  const flow = new PrefixFlow({
    rootSystemPrompt: rootPrompt,
    memoryContext: "Gateway runs on port 8787.",
    maxSteps: 10,
  });

  flow
    .addAgent({
      name: "intake",
      rolePrompt: "Classify task.",
      handler: (_msgs, state) => `ROUTE_PARALLEL: ${state.userInput}`,
      nextAgent: (out) => (out.includes("ROUTE_PARALLEL") ? "reviews" : "writer"),
    })
    .addAgent({
      name: "security",
      rolePrompt: "Audit secrets.",
      handler: async () => {
        await new Promise((r) => setTimeout(r, 25)); // slower branch
        return { output: "SEC_OK", secOk: true };
      },
    })
    .addAgent({
      name: "finops",
      rolePrompt: "Audit USD cost.",
      handler: async () => ({ output: "FINOPS_OK", finopsOk: true }),
    })
    .addParallel({
      name: "reviews",
      agents: ["security", "finops"],
      nextAgent: "writer",
    })
    .addAgent({
      name: "writer",
      rolePrompt: "Summarize.",
      handler: (_msgs, state) => {
        assert.equal(state.artifacts.secOk, true);
        assert.equal(state.artifacts.finopsOk, true);
        return `SHIP | ${state.stepOutputs.reviews}`;
      },
      nextAgent: null,
    });

  const res = await flow.run("intake", "Release v1.13.0");
  assert.equal(res.haltedByBudget, false);
  assert.equal(res.allRootPrefixesPreserved, true);
  assert.deepEqual(
    res.steps.map((s) => s.agentName),
    ["intake", "security", "finops", "writer"],
  );
  // Deterministic merge order: security appears before finops despite finishing later
  assert.ok(res.finalOutput.indexOf("[security]: SEC_OK") < res.finalOutput.indexOf("[finops]: FINOPS_OK"));
});

test("PrefixFlow integrates with CtxirClient and enforces maxCostUsd budget guard", async () => {
  let calls = 0;
  const server = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      calls += 1;
      const body = JSON.parse(Buffer.concat(chunks).toString("utf-8")) as {
        messages: Array<{ role: string; content: string }>;
      };
      assert.equal(body.messages[0].role, "system");
      res.writeHead(200, {
        "Content-Type": "application/json",
        "X-Ctxir-Stable-Prefix-Hash": "deadbeef12345678",
        "X-Ctxir-Est-Cost-Usd": "0.004000",
        "X-Ctxir-Est-Savings-Usd": "0.003600",
      });
      res.end(
        JSON.stringify({
          choices: [{ message: { role: "assistant", content: `reply-${calls}` } }],
        }),
      );
    });
  });

  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const addr = server.address() as { port: number };
  try {
    const client = new CtxirClient({ baseUrl: `http://127.0.0.1:${addr.port}` });
    const flow = new PrefixFlow({
      rootSystemPrompt: "Shared enterprise system prefix.",
      defaultClient: client,
      defaultModel: "gpt-4o",
      maxCostUsd: 0.003, // step 1 spends $0.004 >= $0.003, halting before step 2
      tenantId: "ts-team",
    })
      .addAgent({ name: "a1", rolePrompt: "First step", nextAgent: "a2" })
      .addAgent({ name: "a2", rolePrompt: "Second step", nextAgent: null });

    const res = await flow.run("a1", "Check FinOps guard");
    assert.equal(res.allRootPrefixesPreserved, true);
    assert.equal(res.haltedByBudget, true);
    assert.equal(res.steps.length, 1);
    assert.equal(res.steps[0].prefixHash, "deadbeef12345678");
    assert.equal(res.totalEstimatedCostUsd, 0.004);
    assert.equal(res.totalEstimatedSavingsUsd, 0.0036);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
