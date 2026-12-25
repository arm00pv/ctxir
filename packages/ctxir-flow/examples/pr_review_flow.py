"""Live 15-line multi-agent PR review workflow using `ctxir-flow` + Ollama Cloud.

Usage:
    python examples/pr_review_flow.py
"""

from __future__ import annotations

from dataclasses import dataclass

from ctxir_flow import Flow, Model


@dataclass
class AuditVerdict:
    approved: bool
    summary: str
    risk_score: int


def main() -> None:
    shared_guidelines = "\n".join(
        f"Guideline {i:02d}: Enforce deterministic BLAKE3 prefix hashing, zero PII leaks, and full error handling."
        for i in range(1, 70)
    )
    flow = Flow(
        name="pr-reviewer",
        shared_context=shared_guidelines,
        model=Model.ollama("deepseek-v4.1-flash:1214-cloud"),
        pricing_profile="vllm",
    )

    @flow.agent(output_type=AuditVerdict)
    def security_audit(ctx):  # type: ignore[no-untyped-def]
        """Audit the diff for security issues and return AuditVerdict JSON."""
        return ctx.task

    @flow.agent
    def release_notes(ctx):  # type: ignore[no-untyped-def]
        """Write a concise 1-sentence changelog entry."""
        return ctx.task

    pr_diff = (
        "PR #142: Added per-tenant token-bucket rate limiting to /v1/chat/completions.\n"
        "+ if !rate_limiter.allow(tenant_id, now) {\n"
        "+     return Response::too_many_requests().with_header(\"Retry-After\", \"60\");\n"
        "+ }\n"
    )
    result = flow.run(pr_diff)
    result.assert_cache_budget(min_warm_hit_ratio=0.70)
    print("Root Prefix BLAKE3:", result.root_prefix_hash[:16])
    print("Root Preserved:", result.root_prefix_preserved)
    print("Warm KV-Cache Hit:", f"{result.avg_warm_sim_cache_hit_ratio * 100:.1f}%")
    print("Est. KV Savings:", f"${result.total_savings_usd:.6f}")
    print("Typed Verdict:", result.output_of("security_audit"))
    print("Release Notes:", result.output_of("release_notes"))


if __name__ == "__main__":
    main()
