# `ctxir-gate` GitHub Action

Drop-in CI gate that prevents prompt changes from silently busting LLM KV-cache prefixes or inflating inference costs on Pull Requests.

## Example Workflow (`.github/workflows/ctxir-gate.yml`)

```yaml
name: KV-Cache & FinOps Gate
on: [pull_request]

permissions:
  contents: read
  pull-requests: write

jobs:
  ctxir-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: arm00pv/ctxir/actions/ctxir-gate@main
        with:
          candidate: traces/candidate.jsonl
          baseline: traces/baseline.jsonl
          pricing: anthropic
          min-hit-ratio: "0.70"
          max-cost-increase-pct: "10"
          max-lint-errors: "0"
          compare-healed: "true"
```

## Local CLI Usage

```bash
ctxir gate traces/candidate.jsonl \
  --baseline traces/baseline.jsonl \
  --pricing anthropic \
  --min-hit-ratio 0.70 \
  --max-cost-increase-pct 10 \
  --compare-healed \
  --markdown-out gate-report.md
```
