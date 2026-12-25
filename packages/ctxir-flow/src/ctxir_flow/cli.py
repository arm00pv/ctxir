"""Developer CLI for `ctxir-flow` (`init`, `inspect`, `gate`, `bench`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from ctxir_flow import __version__
from ctxir_flow.flow import Flow
from ctxir_flow.models import Model
from ctxir_flow.review import review_git_diff

_STARTER_APP = '''"""Starter 15-line prefix-native multi-agent workflow built on ctxir-flow."""

from dataclasses import dataclass
from ctxir_flow import Flow, Model


@dataclass
class AuditVerdict:
    approved: bool
    summary: str
    risk_score: int


flow = Flow(
    name="code-review",
    shared_context=(
        "You are a deterministic code review team. "
        "Always check security, performance, and test coverage concisely."
    ),
    model=Model.ollama("lfm3:latest"),
)


@flow.agent(output_type=AuditVerdict)
def security_reviewer(ctx):
    """Audit the change for security regressions and return AuditVerdict JSON."""
    return ctx.task


@flow.agent
def release_notes(ctx):
    """Write a 2-sentence changelog summary based on the task and security review."""
    return ctx.task


if __name__ == "__main__":
    result = flow.run("Added rate limiting to /v1/chat/completions.")
    result.save_trace("run.ctxir-trace.json")
    print("Root Prefix BLAKE3:", result.root_prefix_hash[:16])
    print("Warm KV-Cache Hit:", f"{result.avg_warm_sim_cache_hit_ratio * 100:.1f}%")
    print("Security Verdict:", result.output_of("security_reviewer"))
    print("Release Notes:", result.output_of("release_notes"))
'''


def _cmd_init(target_dir: str) -> int:
    dest = Path(target_dir)
    dest.mkdir(parents=True, exist_ok=True)
    app_file = dest / "flow_app.py"
    if not app_file.exists():
        app_file.write_text(_STARTER_APP, encoding="utf-8")
    print(f"Initialized ctxir-flow starter project at {dest.resolve()}")
    print(f"  Run: python {app_file}")
    print(f"  Gate: ctxir-flow gate run.ctxir-trace.json --min-hit 0.75")
    return 0


def _cmd_inspect(trace_path: str) -> int:
    data = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    print(f"Flow: {data.get('flow_name')} | Root Prefix: {str(data.get('root_prefix_hash', ''))[:16]}")
    print(
        f"Preserved: {data.get('root_prefix_preserved')} | "
        f"Warm Hit: {float(data.get('avg_warm_sim_cache_hit_ratio', 0.0)) * 100:.1f}% | "
        f"Cost: ${float(data.get('total_cost_usd', 0.0)):.6f} | "
        f"Saved: ${float(data.get('total_savings_usd', 0.0)):.6f}"
    )
    for idx, step in enumerate(data.get("steps") or [], start=1):
        ttft_part = f" ttft={step.get('ttft_ms')}ms" if step.get("ttft_ms") is not None else ""
        print(
            f"  {idx}. [{step.get('agent')}] model={step.get('model')} "
            f"sim_hit={float(step.get('sim_cache_hit_ratio', 0.0)) * 100:.1f}% "
            f"tokens={step.get('prompt_tokens')} latency={step.get('latency_ms')}ms{ttft_part} "
            f"spillover={step.get('spillover_reason') or 'none'}"
        )
    return 0


def _cmd_gate(trace_path: str, *, min_hit: float, max_cost: float | None) -> int:
    data = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    violations: list[str] = []
    if not data.get("root_prefix_preserved", True):
        violations.append("root KV prefix diverged across steps")
    warm_hit = float(data.get("avg_warm_sim_cache_hit_ratio") or 0.0)
    if len(data.get("steps") or []) >= 2 and warm_hit + 1e-9 < min_hit:
        violations.append(f"warm hit {warm_hit * 100:.1f}% < threshold {min_hit * 100:.1f}%")
    cost = float(data.get("total_cost_usd") or 0.0)
    if max_cost is not None and cost > max_cost + 1e-9:
        violations.append(f"cost ${cost:.6f} > max ${max_cost:.6f}")
    if violations:
        print("ctxir-flow GATE FAILED:")
        for v in violations:
            print(f"  - {v}")
        return 1
    print(
        f"ctxir-flow GATE PASSED: root_preserved=True, warm_hit={warm_hit * 100:.1f}%, cost=${cost:.6f}"
    )
    return 0


def _cmd_bench(model_name: str, base_url: str, *, compare_naive: bool = False) -> int:
    import time
    import urllib.request
    import ctxir

    shared_rules = "\n".join(
        f"Architecture Invariant {i:02d}: Keep deterministic BLAKE3 prefix hashing, immutable system prompts, and strict zero-PII telemetry."
        for i in range(1, 70)
    )
    task = "Migrate authentication tokens to short-lived JWTs."

    if compare_naive:
        naive_sim = ctxir.PrefixCacheSimulator(500_000, ctxir.PricingModel.vllm_cluster())
        naive_hits: list[float] = []
        naive_warm_ms = 0.0
        for idx, (aname, inst) in enumerate(
            [
                ("planner", "Draft a 1-sentence plan."),
                ("reviewer", "Verify the plan against Invariant 01 in 1 sentence."),
                ("approver", "Reply APPROVED or REJECTED in 3 words."),
            ]
        ):
            nsys = f"Timestamp: 2026-12-25T10:00:0{idx}Z | Agent: {aname}\n{inst}\n\n{shared_rules}"
            nframe = (
                ctxir.ContextFrame()
                .with_pinned_prefix("sys", nsys)
                .with_turn("user", "user", task)
            )
            naive_hits.append(float(naive_sim.eval_request(nframe).cache_hit_ratio))
            req = urllib.request.Request(
                f"{base_url.rstrip('/')}/api/chat",
                data=json.dumps(
                    {
                        "model": model_name,
                        "messages": [{"role": "system", "content": nsys}, {"role": "user", "content": task}],
                        "stream": False,
                        "options": {"temperature": 0.0, "num_predict": 16},
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=180.0) as r:
                r.read()
            if idx > 0:
                naive_warm_ms += (time.perf_counter() - t0) * 1000.0
        naive_warm_hit = sum(naive_hits[1:]) / max(1, len(naive_hits) - 1)
    else:
        naive_warm_ms = 0.0
        naive_warm_hit = 0.0

    flow = Flow(
        name="live-bench",
        shared_context=shared_rules,
        model=Model.ollama(model_name, base_url=base_url),
        pricing_profile="vllm",
    )

    @flow.agent(max_tokens=16)
    def planner(ctx):  # type: ignore[no-untyped-def]
        """Draft a 1-sentence plan."""
        return ctx.task

    @flow.agent(max_tokens=16)
    def reviewer(ctx):  # type: ignore[no-untyped-def]
        """Verify the plan against Invariant 01 in 1 sentence."""
        return ctx.task

    @flow.agent(max_tokens=16)
    def approver(ctx):  # type: ignore[no-untyped-def]
        """Reply APPROVED or REJECTED in 3 words."""
        return ctx.task

    res = None
    for evt in flow.stream(task):
        if evt.kind == "flow_done":
            res = evt.result
    assert res is not None

    print(
        f"ctxir-flow live bench ({model_name}): root_preserved={res.root_prefix_preserved}, "
        f"warm_sim_hit={res.avg_warm_sim_cache_hit_ratio * 100:.1f}%, "
        f"est_savings=${res.total_savings_usd:.6f}"
    )
    for s in res.steps:
        ttft_s = f", ttft={s.ttft_ms:.0f}ms" if s.ttft_ms is not None else ""
        print(
            f"  - {s.agent}: tokens={s.prompt_tokens}, sim_hit={s.sim_cache_hit_ratio * 100:.1f}%, "
            f"latency={s.latency_ms:.0f}ms{ttft_s}"
        )
    if compare_naive:
        flow_warm_ms = sum(s.latency_ms for s in res.steps[1:])
        speedup = (naive_warm_ms / flow_warm_ms) if flow_warm_ms > 0 else 1.0
        print(
            f"Head-to-Head vs Naive: warm_hit {naive_warm_hit * 100:.1f}% -> {res.avg_warm_sim_cache_hit_ratio * 100:.1f}% | "
            f"warm_latency {naive_warm_ms:.0f}ms -> {flow_warm_ms:.0f}ms ({speedup:.2f}x)"
        )
    return 0


def _cmd_review(
    repo: str,
    rev: str,
    model_name: str,
    base_url: str,
    *,
    hybrid_local: str | None = None,
    stream: bool = False,
    save_trace: str | None = None,
    min_hit: float | None = None,
    mock: bool = False,
) -> int:
    def _on_evt(evt):  # type: ignore[no-untyped-def]
        if evt.kind == "agent_start":
            print(f"\n[{evt.agent}]", flush=True)
        elif evt.kind == "tool_call":
            print(f"  [mcp tool -> {evt.tool_name}({evt.text})]", flush=True)
        elif evt.kind == "token":
            print(evt.text, end="", flush=True)
        elif evt.kind == "agent_done":
            print("", flush=True)

    res = review_git_diff(
        repo_path=repo,
        rev_range=rev,
        model_name=model_name,
        base_url=base_url,
        hybrid_local_model=hybrid_local,
        stream=stream,
        on_event=_on_evt if stream else None,
        mock=mock,
    )
    if save_trace:
        res.save_trace(save_trace)
    print(
        f"ctxir-flow review ({rev}): root_preserved={res.root_prefix_preserved}, "
        f"warm_hit={res.avg_warm_sim_cache_hit_ratio * 100:.1f}%, "
        f"mcp_tools_blake3={res.tools_fingerprint[:16]}, savings=${res.total_savings_usd:.6f}"
    )
    print("  Security    :", res.output_of("security_auditor"))
    print("  Architecture:", res.output_of("architecture_reviewer"))
    if not stream:
        print("  Summary     :\n" + str(res.output_of("release_summarizer")))
    if min_hit is not None:
        res.assert_cache_budget(min_warm_hit_ratio=min_hit)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ctxir-flow",
        description="Prefix-native multi-agent workflow framework built on ctxir",
    )
    parser.add_argument("--version", action="version", version=f"ctxir-flow {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Scaffold a starter ctxir-flow multi-agent project")
    p_init.add_argument("directory", nargs="?", default=".", help="Target directory")

    p_insp = sub.add_parser("inspect", help="Inspect a saved .ctxir-trace.json run trace")
    p_insp.add_argument("trace_file", help="Path to trace JSON file")

    p_gate = sub.add_parser("gate", help="Assert KV-cache hit & cost thresholds in CI")
    p_gate.add_argument("trace_file", help="Path to trace JSON file")
    p_gate.add_argument("--min-hit", type=float, default=0.75, help="Min warm cache hit ratio (default: 0.75)")
    p_gate.add_argument("--max-cost-usd", type=float, default=None, help="Optional max run cost in USD")

    p_bench = sub.add_parser("bench", help="Run a live 3-agent prefix-sharing benchmark against Ollama")
    p_bench.add_argument("--model", default="deepseek-v4.1-flash:1214-cloud")
    p_bench.add_argument("--base-url", default="http://127.0.0.1:11434")
    p_bench.add_argument("--compare-naive", action="store_true", help="Also run a naive baseline for head-to-head comparison")

    p_rev = sub.add_parser("review", help="Run a prefix-native 3-agent Git diff review with live MCP repo tools")
    p_rev.add_argument("--repo", default=".", help="Path to Git repository")
    p_rev.add_argument("--rev", default="HEAD~1..HEAD", help="Git revision range to review")
    p_rev.add_argument("--model", default="deepseek-v4.1-flash:1214-cloud")
    p_rev.add_argument("--base-url", default="http://127.0.0.1:11434")
    p_rev.add_argument("--hybrid-local", default=None, help="Optional local Ollama model with cloud spillover")
    p_rev.add_argument("--stream", action="store_true", help="Stream tokens live with TTFT")
    p_rev.add_argument("--save-trace", default=None, help="Optional path to save .ctxir-trace.json")
    p_rev.add_argument("--min-hit", type=float, default=None, help="Optional CI warm KV-cache hit gate")
    p_rev.add_argument("--mock", action="store_true", help="Run offline using deterministic MockModel")

    args = parser.parse_args(argv)
    if args.command == "init":
        return _cmd_init(args.directory)
    if args.command == "inspect":
        return _cmd_inspect(args.trace_file)
    if args.command == "gate":
        return _cmd_gate(args.trace_file, min_hit=args.min_hit, max_cost=args.max_cost_usd)
    if args.command == "bench":
        return _cmd_bench(args.model, args.base_url, compare_naive=args.compare_naive)
    if args.command == "review":
        return _cmd_review(
            args.repo,
            args.rev,
            args.model,
            args.base_url,
            hybrid_local=args.hybrid_local,
            stream=args.stream,
            save_trace=args.save_trace,
            min_hit=args.min_hit,
            mock=args.mock,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
