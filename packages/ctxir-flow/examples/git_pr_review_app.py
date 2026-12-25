"""Flagship live example: Prefix-native multi-agent Git PR Reviewer with live MCP repo tools.

Usage:
    python examples/git_pr_review_app.py --repo . --rev HEAD~1..HEAD --stream
    python examples/git_pr_review_app.py --repo . --mock
"""

from __future__ import annotations

import argparse
import sys

from ctxir_flow.review import review_git_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Live multi-agent Git PR Reviewer powered by ctxir-flow + MCP")
    parser.add_argument("--repo", default=".", help="Git repository path")
    parser.add_argument("--rev", default="HEAD~1..HEAD", help="Git revision range")
    parser.add_argument("--model", default="deepseek-v4.1-flash:1214-cloud")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--hybrid-local", default=None, help="Optional local Ollama model (e.g. lfm3:latest)")
    parser.add_argument("--stream", action="store_true", help="Stream tokens live with TTFT")
    parser.add_argument("--mock", action="store_true", help="Run offline with deterministic MockModel")
    args = parser.parse_args()

    def _printer(evt):  # type: ignore[no-untyped-def]
        if evt.kind == "agent_start":
            print(f"\n--- [{evt.agent}] ---", flush=True)
        elif evt.kind == "token":
            print(evt.text, end="", flush=True)
        elif evt.kind == "agent_done":
            print(f"\n[{evt.agent} done | ttft={evt.ttft_ms}ms | sim_hit={evt.step.sim_cache_hit_ratio * 100:.1f}%]", flush=True)

    result = review_git_diff(
        repo_path=args.repo,
        rev_range=args.rev,
        model_name=args.model,
        base_url=args.base_url,
        hybrid_local_model=args.hybrid_local,
        stream=args.stream,
        on_event=_printer if args.stream else None,
        mock=args.mock,
    )
    print("\n=== ctxir-flow PR Review Telemetry ===", flush=True)
    print(f"Root Prefix BLAKE3 : {result.root_prefix_hash[:16]}")
    print(f"MCP Tools BLAKE3   : {result.tools_fingerprint[:16]}")
    print(f"Root Preserved     : {result.root_prefix_preserved}")
    print(f"Warm KV-Cache Hit  : {result.avg_warm_sim_cache_hit_ratio * 100:.1f}%")
    print(f"Est. KV Savings    : ${result.total_savings_usd:.6f}")
    print("Security Report    :", result.output_of("security_auditor"))
    print("Architecture Report:", result.output_of("architecture_reviewer"))
    if not args.stream:
        print("\nPR Summary:\n" + str(result.output_of("release_summarizer")))
    sys.exit(0)


if __name__ == "__main__":
    main()
