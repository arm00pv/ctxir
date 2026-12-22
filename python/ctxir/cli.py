"""ctxir Python CLI (invoked via `ctxir` or `python -m ctxir`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from ctxir import (
    CompileOptions,
    ContextFrame,
    PrefixCacheSimulator,
    PricingModel,
    compare_workloads,
    lint_sequence,
)


def _load_frame(path: str) -> ContextFrame:
    return ContextFrame.from_json(Path(path).read_text(encoding="utf-8"))


def _load_trace(path: str) -> list[ContextFrame]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a JSON array of ContextFrame objects")
    return [ContextFrame.from_json(json.dumps(item)) for item in raw]


def _pricing_by_name(name: str) -> PricingModel:
    if name == "vllm":
        return PricingModel.vllm_cluster()
    if name == "anthropic":
        return PricingModel.anthropic_like()
    if name == "openai":
        return PricingModel.openai_like()
    raise ValueError(f"unknown pricing preset: {name}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ctxir",
        description="Prefix-cache-safe Context IR CLI (lint, diff, sim, compile, tokens)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_lint = sub.add_parser("lint", help="Lint a frame or trace JSON file")
    p_lint.add_argument("path", help="Path to frame or trace JSON file")
    p_lint.add_argument("--fail-on-error", action="store_true", help="Exit 2 on lint errors")
    p_lint.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_diff = sub.add_parser("diff", help="Compare KV-cache prefix reuse between two frames")
    p_diff.add_argument("left", help="Baseline frame JSON path")
    p_diff.add_argument("right", help="Candidate frame JSON path")
    p_diff.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_sim = sub.add_parser("sim", help="Simulate prefix-cache hits and cost savings on a trace")
    p_sim.add_argument("trace", help="Trace JSON array path")
    p_sim.add_argument("--baseline", help="Optional baseline trace JSON path for comparison")
    p_sim.add_argument(
        "--pricing", choices=["vllm", "anthropic", "openai"], default="vllm"
    )
    p_sim.add_argument("--capacity", type=int, default=500_000)
    p_sim.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_comp = sub.add_parser("compile", help="Compile a frame JSON into provider wire payload")
    p_comp.add_argument("frame", help="Frame JSON path")
    p_comp.add_argument(
        "--provider",
        required=True,
        choices=["openai", "openai_responses", "anthropic", "gemini", "bedrock_converse", "vllm"],
    )
    p_comp.add_argument("--model", required=True)
    p_comp.add_argument("--max-tokens", type=int, default=None)
    p_comp.add_argument("--headers", action="store_true", help="Include routing headers in output")

    p_tok = sub.add_parser("tokens", help="Count tokens using a calibrated tokenizer profile")
    p_tok.add_argument("frame", help="Frame JSON path")
    p_tok.add_argument(
        "--profile",
        choices=[
            "bytes_div4",
            "openai_cl100k",
            "anthropic_claude",
            "gemini_sentencepiece",
            "llama3_bpe",
        ],
        default="openai_cl100k",
    )
    p_tok.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    args = parser.parse_args(argv)

    if args.command == "lint":
        raw_text = Path(args.path).read_text(encoding="utf-8").lstrip()
        if raw_text.startswith("["):
            frames = _load_trace(args.path)
            rep = lint_sequence(frames)
            out = {
                "transitions_checked": rep.transitions_checked,
                "average_prefix_hit_ratio": rep.average_prefix_hit_ratio,
                "wasted_prefill_tokens": rep.wasted_prefill_tokens,
                "has_errors": rep.has_errors,
                "findings": [
                    {
                        "code": f.code,
                        "severity": f.severity,
                        "block_id": f.block_id,
                        "stratum": f.stratum,
                        "step_index": f.step_index,
                        "message": f.message,
                        "suggestion": f.suggestion,
                    }
                    for f in rep.findings
                ],
            }
            if args.as_json:
                print(json.dumps(out, indent=2))
            else:
                print(
                    f"Sequence lint ({len(frames)} frames): avg_hit={rep.average_prefix_hit_ratio * 100:.1f}%, "
                    f"wasted_tokens={rep.wasted_prefill_tokens}, findings={len(rep.findings)}"
                )
            return 2 if (args.fail_on_error and rep.has_errors) else 0
        else:
            frame = _load_frame(args.path)
            rep = frame.lint()
            out = {
                "has_errors": rep.has_errors,
                "is_clean": rep.is_clean,
                "findings": [
                    {
                        "code": f.code,
                        "severity": f.severity,
                        "block_id": f.block_id,
                        "stratum": f.stratum,
                        "message": f.message,
                        "suggestion": f.suggestion,
                    }
                    for f in rep.findings
                ],
            }
            if args.as_json:
                print(json.dumps(out, indent=2))
            else:
                print(
                    f"Frame lint ({len(frame)} blocks): findings={len(rep.findings)}, has_errors={rep.has_errors}"
                )
            return 2 if (args.fail_on_error and rep.has_errors) else 0

    if args.command == "diff":
        left = _load_frame(args.left)
        right = _load_frame(args.right)
        cmp = left.compare_prefix(right)
        div = cmp.first_divergence
        out = {
            "matched_blocks": cmp.matched_blocks,
            "total_right_blocks": cmp.total_right_blocks,
            "matched_tokens": cmp.matched_tokens,
            "total_right_tokens": cmp.total_right_tokens,
            "prefix_hit_ratio": cmp.prefix_hit_ratio,
            "first_divergence": (
                None
                if div is None
                else {
                    "index": div.index,
                    "reason": div.reason,
                    "left_block_id": div.left_block_id,
                    "right_block_id": div.right_block_id,
                }
            ),
        }
        if args.as_json:
            print(json.dumps(out, indent=2))
        else:
            print(
                f"Prefix match: {cmp.matched_blocks}/{cmp.total_right_blocks} blocks, "
                f"{cmp.prefix_hit_ratio * 100:.1f}% hit ratio"
            )
        return 0

    if args.command == "sim":
        pricing = _pricing_by_name(args.pricing)
        frames = _load_trace(args.trace)
        if args.baseline:
            base = _load_trace(args.baseline)
            cmp = compare_workloads(base, frames, capacity_tokens=args.capacity, pricing=pricing)
            out = {
                "baseline_hit_ratio": cmp.baseline.overall_hit_ratio,
                "optimized_hit_ratio": cmp.optimized.overall_hit_ratio,
                "hit_ratio_delta": cmp.hit_ratio_delta,
                "prefill_tokens_saved": cmp.prefill_tokens_saved,
                "baseline_cost_usd": cmp.baseline.total_actual_cost_usd,
                "optimized_cost_usd": cmp.optimized.total_actual_cost_usd,
                "cost_reduction_pct": cmp.cost_reduction_pct,
            }
            if args.as_json:
                print(json.dumps(out, indent=2))
            else:
                print(
                    f"Hit ratio: {cmp.baseline.overall_hit_ratio * 100:.1f}% -> "
                    f"{cmp.optimized.overall_hit_ratio * 100:.1f}% | "
                    f"Cost cut: {cmp.cost_reduction_pct:.1f}%"
                )
        else:
            sim = PrefixCacheSimulator(capacity_tokens=args.capacity, pricing=pricing)
            summary = sim.eval_batch(frames)
            out = {
                "total_requests": summary.total_requests,
                "overall_hit_ratio": summary.overall_hit_ratio,
                "total_cached_tokens": summary.total_cached_tokens,
                "total_tokens": summary.total_tokens,
                "total_actual_cost_usd": summary.total_actual_cost_usd,
                "cost_reduction_pct": summary.cost_reduction_pct,
            }
            if args.as_json:
                print(json.dumps(out, indent=2))
            else:
                print(
                    f"Simulation ({summary.total_requests} calls): "
                    f"hit={summary.overall_hit_ratio * 100:.1f}%, "
                    f"cost=${summary.total_actual_cost_usd:.5f} ({summary.cost_reduction_pct:.1f}% saved)"
                )
        return 0

    if args.command == "compile":
        frame = _load_frame(args.frame)
        opts = CompileOptions(args.model, max_tokens=args.max_tokens)
        req = frame.compile(args.provider, opts)
        if args.headers:
            print(
                json.dumps(
                    {
                        "provider": req.provider,
                        "model": req.model,
                        "headers": req.headers,
                        "payload": req.payload,
                        "warnings": req.warnings,
                    },
                    indent=2,
                )
            )
        else:
            print(req.payload_json())
        return 0

    if args.command == "tokens":
        frame = _load_frame(args.frame)
        rep = frame.count_tokens(args.profile)
        out = {
            "profile": rep.profile,
            "total_tokens": rep.total_tokens,
            "block_tokens": [{"block_id": bid, "tokens": n} for bid, n in rep.block_tokens],
        }
        if args.as_json:
            print(json.dumps(out, indent=2))
        else:
            print(f"Token count (profile={rep.profile}): {rep.total_tokens} total tokens")
            for bid, n in rep.block_tokens:
                print(f"  {bid:<24} {n:>8}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
