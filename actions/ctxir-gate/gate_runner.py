"""Unified runner for `arm00pv/ctxir-gate` supporting both `ctxir` frame traces and `ctxir-flow.trace.v1` traces."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def _is_flow_trace(path: Path) -> bool:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(raw, dict) and raw.get("schema") == "ctxir-flow.trace.v1"
    except Exception:
        return False


def _evaluate_flow_trace(
    candidate_path: Path,
    *,
    baseline_path: Path | None,
    min_hit_ratio: float,
    max_cost_usd: float | None,
    max_cost_increase_pct: float | None,
    markdown_out: Path,
) -> int:
    cand: dict[str, Any] = json.loads(candidate_path.read_text(encoding="utf-8"))
    base: dict[str, Any] | None = (
        json.loads(baseline_path.read_text(encoding="utf-8")) if (baseline_path and baseline_path.is_file()) else None
    )

    preserved = bool(cand.get("root_prefix_preserved", True))
    steps = list(cand.get("steps") or [])
    warm_hit = float(cand.get("avg_warm_sim_cache_hit_ratio") or 0.0)
    cost = float(cand.get("total_cost_usd") or 0.0)
    savings = float(cand.get("total_savings_usd") or 0.0)

    violations: list[str] = []
    if not preserved:
        violations.append("Root KV-cache prefix diverged across multi-agent steps")
    if len(steps) >= 2 and warm_hit + 1e-9 < min_hit_ratio:
        violations.append(f"Warm KV-cache hit ratio {warm_hit * 100:.1f}% < threshold {min_hit_ratio * 100:.1f}%")
    if max_cost_usd is not None and cost > max_cost_usd + 1e-9:
        violations.append(f"Total run cost ${cost:.6f} exceeded max-cost-usd ${max_cost_usd:.6f}")

    delta_line = ""
    if base is not None:
        base_cost = float(base.get("total_cost_usd") or 0.0)
        base_hit = float(base.get("avg_warm_sim_cache_hit_ratio") or 0.0)
        hit_pp = (warm_hit - base_hit) * 100.0
        cost_pct = ((cost - base_cost) / base_cost * 100.0) if base_cost > 0 else 0.0
        delta_line = f"| Delta vs Baseline | `{hit_pp:+.1f} pp` hit | `{cost_pct:+.1f}%` cost (`${base_cost:.6f}` -> `${cost:.6f}`) |"
        if max_cost_increase_pct is not None and cost_pct > max_cost_increase_pct + 1e-9:
            violations.append(f"Cost increased by {cost_pct:.1f}% > allowed {max_cost_increase_pct:.1f}%")

    passed = len(violations) == 0
    badge = "PASSED" if passed else "FAILED"
    lines = [
        "<!-- ctxir-gate-comment -->",
        f"## `ctxir-gate` Multi-Agent KV-Cache & FinOps Gate: **{badge}**",
        "",
        f"- **Flow**: `{cand.get('flow_name', 'unknown')}` (`ctxir-flow.trace.v1`)",
        f"- **Root Prefix Hash**: `{str(cand.get('root_prefix_hash', ''))[:16]}` (preserved: `{preserved}`)",
        "",
        "| Metric | Value | Threshold / Context |",
        "| --- | ---: | --- |",
        f"| Warm KV-Cache Hit Ratio | **`{warm_hit * 100:.1f}%`** | min `{min_hit_ratio * 100:.1f}%` |",
        f"| Estimated Run Cost | `${cost:.6f}` | saved `${savings:.6f}` via KV reuse |",
    ]
    if delta_line:
        lines.append(delta_line)

    if steps:
        lines.extend(
            [
                "",
                "### Per-Agent Breakdown",
                "| Agent | Model | Tokens | Sim Hit | Latency | TTFT |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for s in steps:
            ttft = f"{s['ttft_ms']}ms" if s.get("ttft_ms") is not None else "—"
            lines.append(
                f"| `{s.get('agent')}` | `{s.get('model')}` | `{s.get('prompt_tokens')}` | "
                f"`{float(s.get('sim_cache_hit_ratio') or 0.0) * 100:.1f}%` | "
                f"`{s.get('latency_ms')}ms` | `{ttft}` |"
            )

    if violations:
        lines.extend(["", "### Violations"])
        for v in violations:
            lines.append(f"- {v}")

    lines.append("")
    lines.append("_Powered by [`arm00pv/ctxir-gate`](https://github.com/arm00pv/ctxir-gate) & [`ctxir`](https://github.com/arm00pv/ctxir)_")
    report_md = "\n".join(lines) + "\n"
    markdown_out.parent.mkdir(parents=True, exist_ok=True)
    markdown_out.write_text(report_md, encoding="utf-8")
    print(report_md)
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ctxir-gate unified runner")
    parser.add_argument("candidate")
    parser.add_argument("--baseline", default="")
    parser.add_argument("--pricing", default="anthropic")
    parser.add_argument("--min-hit-ratio", type=float, default=0.5)
    parser.add_argument("--max-cost-usd", default="")
    parser.add_argument("--max-cost-increase-pct", default="")
    parser.add_argument("--max-lint-errors", default="0")
    parser.add_argument("--compare-healed", action="store_true")
    parser.add_argument("--markdown-out", required=True)
    args = parser.parse_args(argv)

    cand_path = Path(args.candidate)
    md_path = Path(args.markdown_out)
    if _is_flow_trace(cand_path):
        return _evaluate_flow_trace(
            cand_path,
            baseline_path=Path(args.baseline) if args.baseline else None,
            min_hit_ratio=args.min_hit_ratio,
            max_cost_usd=float(args.max_cost_usd) if args.max_cost_usd else None,
            max_cost_increase_pct=float(args.max_cost_increase_pct) if args.max_cost_increase_pct else None,
            markdown_out=md_path,
        )

    cmd = [
        sys.executable,
        "-m",
        "ctxir",
        "gate",
        args.candidate,
        "--pricing",
        args.pricing,
        "--min-hit-ratio",
        str(args.min_hit_ratio),
        "--max-lint-errors",
        str(args.max_lint_errors),
        "--markdown-out",
        str(md_path),
    ]
    if args.baseline:
        cmd.extend(["--baseline", args.baseline])
    if args.max_cost_increase_pct:
        cmd.extend(["--max-cost-increase-pct", args.max_cost_increase_pct])
    if args.compare_healed:
        cmd.append("--compare-healed")
    proc = subprocess.run(cmd, check=False)
    if md_path.is_file():
        txt = md_path.read_text(encoding="utf-8")
        if "<!-- ctxir-gate-comment -->" not in txt:
            md_path.write_text("<!-- ctxir-gate-comment -->\n" + txt, encoding="utf-8")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
