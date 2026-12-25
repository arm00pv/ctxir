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
        print(
            f"  {idx}. [{step.get('agent')}] model={step.get('model')} "
            f"sim_hit={float(step.get('sim_cache_hit_ratio', 0.0)) * 100:.1f}% "
            f"tokens={step.get('prompt_tokens')} latency={step.get('latency_ms')}ms "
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


def _cmd_bench(model_name: str, base_url: str) -> int:
    shared_rules = "\n".join(
        f"Architecture Invariant {i:02d}: Keep deterministic BLAKE3 prefix hashing and strict zero-PII telemetry."
        for i in range(1, 35)
    )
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

    res = flow.run("Migrate authentication tokens to short-lived JWTs.")
    print(
        f"ctxir-flow live bench ({model_name}): root_preserved={res.root_prefix_preserved}, "
        f"warm_sim_hit={res.avg_warm_sim_cache_hit_ratio * 100:.1f}%, "
        f"est_savings=${res.total_savings_usd:.6f}"
    )
    for s in res.steps:
        print(
            f"  - {s.agent}: tokens={s.prompt_tokens}, sim_hit={s.sim_cache_hit_ratio * 100:.1f}%, "
            f"latency={s.latency_ms:.0f}ms"
        )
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

    args = parser.parse_args(argv)
    if args.command == "init":
        return _cmd_init(args.directory)
    if args.command == "inspect":
        return _cmd_inspect(args.trace_file)
    if args.command == "gate":
        return _cmd_gate(args.trace_file, min_hit=args.min_hit, max_cost=args.max_cost_usd)
    if args.command == "bench":
        return _cmd_bench(args.model, args.base_url)
    return 1


if __name__ == "__main__":
    sys.exit(main())
