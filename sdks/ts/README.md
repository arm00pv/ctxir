# `@ctxir/sdk` — Zero-Dependency TypeScript / JavaScript SDK for `ctxir`

Typed client and drop-in `fetch` wrapper for connecting web apps, Node.js services, Deno/Bun workers, and browser/IDE extensions to a running `ctxir proxy` or native Rust `ctxir-proxy` gateway.

## Usage

### 1. Drop-In Wrapper for Official OpenAI / Anthropic JS SDKs
```ts
import OpenAI from "openai";
import { CtxirClient } from "@ctxir/sdk";

const ctxir = new CtxirClient({
  baseUrl: "http://127.0.0.1:8787",
  proxyApiKey: process.env.CTXIR_PROXY_API_KEY,
  tenant: "acme-prod",
});

const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
  baseURL: `${ctxir.baseUrl}/v1`,
  fetch: ctxir.createSdkFetch({
    onMeta: (meta) => {
      console.log("cache healed:", meta.autoHealed, "quota remaining:", meta.tenantQuota?.remaining);
    },
  }),
});
```

### 2. Direct Typed Client & Prefix-Heal Dry-Run (`inspect`)
```ts
import { CtxirClient } from "@ctxir/sdk";

const client = new CtxirClient({
  baseUrl: "http://127.0.0.1:8787",
  proxyApiKey: process.env.CTXIR_PROXY_API_KEY,
  tenant: "acme",
});

const preview = await client.inspect({
  model: "gpt-4o",
  messages: [
    { role: "system", content: "Rules.\nrequest_id: req-42" },
    { role: "user", content: "Summarize status." },
  ],
});
console.log(preview.auto_healed, preview.stable_prefix_hash);

const { data, meta } = await client.chatCompletions({
  model: "gpt-4o",
  messages: [{ role: "user", content: "Hello" }],
});
console.log(data, meta.targetReplica, meta.tenantQuota);
```

### 3. Verify Signed Governance Webhooks (`X-Ctxir-Signature-256`)
```ts
import { verifyWebhookSignature } from "@ctxir/sdk";

const ok = await verifyWebhookSignature(
  rawRequestBody,
  req.headers.get("x-ctxir-signature-256"),
  process.env.CTXIR_WEBHOOK_SECRET!,
);
if (!ok) return new Response("Invalid signature", { status: 401 });
```

### 4. Browser / IDE Extensions (CORS)
Start `ctxir-proxy` with `--cors-origin https://your-app.example.com` (or `CTXIR_CORS_ORIGIN`) so browser and VS Code/Chrome extensions can read `X-Ctxir-*` and `X-RateLimit-*` headers directly.

## Run Tests (Zero Dependencies)
```bash
node --test test/client.test.ts
```
