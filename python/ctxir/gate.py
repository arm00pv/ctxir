"""ctxir-gate: Cache-Aware Prompt & Cost Regression CI Gate.

Evaluates multi-turn ContextFrame snapshots or OpenAI/Anthropic message traces
(JSON or JSONL) for KV-cache prefix stability, lint regressions, USD cost deltas
against a baseline trace, and recoverable auto-heal savings, emitting CI-ready
exit codes, structured JSON, and GitHub Pull Request Markdown reports.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ctxir._core import (
    ContextFrame,
    PrefixCacheSimulator,
    PricingModel,
    lint_sequence,
)
from ctxir.adapters import messages_to_frame


def _pricing_model(name: str) -> PricingModel:
    key = name.strip().lower()
    if key == "vllm":
        return PricingModel.vllm_cluster()
    if key == "openai":
        return PricingModel.openai_like()
    if key == "anthropic":
        return PricingModel.anthropic_like()
    raise ValueError(f"unknown pricing profile {name!r}; expected vllm, openai, or anthropic")


def _item_to_frame(item: Any, *, auto_heal: bool = False) -> ContextFrame:
    if isinstance(item, ContextFrame):
        return item
    if not isinstance(item, dict):
        raise ValueError("Each gate trace entry must be a JSON object")

    # Native ContextFrame snapshot JSON
    if "blocks" in item and isinstance(item["blocks"], list):
        return ContextFrame.from_json(json.dumps(item))

    # OpenAI Chat / Anthropic Messages / Responses-like payload
    messages_raw = item.get("messages")
    if isinstance(messages_raw, list):
        messages: list[dict[str, Any]] = []
        if "system" in item and item["system"]:
            messages.append({"role": "system", "content": item["system"]})
        messages.extend(messages_raw)
        tools = item.get("tools")
        frame, _ = messages_to_frame(
            messages,
            tools=tools if isinstance(tools, list) else None,
            extract_volatile_ephemerals=auto_heal,
        )
        return frame

    # OpenAI Responses API style (`instructions` + `input`)
    if "instructions" in item or "input" in item:
        messages = []
        if item.get("instructions"):
            messages.append({"role": "system", "content": str(item["instructions"])})
        inp = item.get("input")
        if isinstance(inp, str):
            messages.append({"role": "user", "content": inp})
        elif isinstance(inp, list):
            for entry in inp:
                if isinstance(entry, dict):
                    messages.append(entry)
                else:
                    messages.append({"role": "user", "content": str(entry)})
        tools = item.get("tools")
        frame, _ = messages_to_frame(
            messages,
            tools=tools if isinstance(tools, list) else None,
            extract_volatile_ephemerals=auto_heal,
        )
        return frame

    raise ValueError(
        "Unsupported gate trace entry: expected a ContextFrame JSON ('blocks'), "
        "OpenAI/Anthropic request ('messages'), or Responses payload ('instructions'/'input')."
    )


def load_gate_frames(
    source: str | Path | Sequence[Any],
    *,
    auto_heal: bool = False,
) -> list[ContextFrame]:
    """Load one or more frames from a JSON file, JSONL file, or in-memory sequence."""
    if isinstance(source, (str, Path)):
        raw_text = Path(source).read_text(encoding="utf-8").strip()
        if not raw_text:
            raise ValueError(f"Gate trace file {source} is empty")
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            # Parse as JSONL (one JSON object per non-empty line)
            items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
            return [_item_to_frame(item, auto_heal=auto_heal) for item in items]
        if isinstance(parsed, list):
            if not parsed:
                raise ValueError(f"Gate trace array in {source} is empty")
            return [_item_to_frame(item, auto_heal=auto_heal) for item in parsed]
        return [_item_to_frame(parsed, auto_heal=auto_heal)]

    items = list(source)
    if not items:
        raise ValueError("Gate trace sequence must not be empty")
    return [_item_to_frame(item, auto_heal=auto_heal) for item in items]


@dataclass(frozen=True)
class GateThresholds:
    """Pass/fail regression policy enforced by `ctxir-gate`."""

    min_hit_ratio: float = 0.0
    max_cost_increase_pct: float | None = None
    max_lint_errors: int | None = 0


@dataclass(frozen=True)
class GateMetrics:
    turns: int
    total_tokens: int
    cached_tokens: int
    hit_ratio: float
    actual_cost_usd: float
    uncached_cost_usd: float
    saved_usd: float
    lint_errors: int
    lint_warnings: int
    prefix_hash_final: str


@dataclass(frozen=True)
class GateReport:
    passed: bool
    pricing_profile: str
    candidate: GateMetrics
    baseline: GateMetrics | None = None
    healed: GateMetrics | None = None
    cost_delta_usd: float | None = None
    cost_delta_pct: float | None = None
    hit_ratio_delta: float | None = None
    prefix_diverged_at: int | None = None
    prefix_divergence_reason: str | None = None
    violations: list[str] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        badge = "PASS" if self.passed else "FAIL"
        icon = "✅" if self.passed else "❌"
        lines: list[str] = [
            f"## {icon} `ctxir-gate` KV-Cache & FinOps Check: **{badge}**",
            "",
            f"- **Pricing profile**: `{self.pricing_profile}`",
            f"- **Candidate turns**: `{self.candidate.turns}` | **Final prefix hash**: `{self.candidate.prefix_hash_final[:16]}`",
            "",
            "| Metric | Candidate |"
            + (" Baseline |" if self.baseline else "")
            + (" Auto-Healed Potential |" if self.healed else ""),
            "| --- | ---: |"
            + (" ---: |" if self.baseline else "")
            + (" ---: |" if self.healed else ""),
        ]

        def _row(label: str, c_val: str, b_val: str | None = None, h_val: str | None = None) -> str:
            row = f"| {label} | {c_val} |"
            if self.baseline is not None:
                row += f" {b_val or '-'} |"
            if self.healed is not None:
                row += f" {h_val or '-'} |"
            return row

        lines.append(
            _row(
                "KV-Cache Hit Ratio",
                f"{self.candidate.hit_ratio * 100:.1f}%",
                f"{self.baseline.hit_ratio * 100:.1f}%" if self.baseline else None,
                f"{self.healed.hit_ratio * 100:.1f}%" if self.healed else None,
            )
        )
        lines.append(
            _row(
                "Cached / Total Tokens",
                f"{self.candidate.cached_tokens:,} / {self.candidate.total_tokens:,}",
                f"{self.baseline.cached_tokens:,} / {self.baseline.total_tokens:,}" if self.baseline else None,
                f"{self.healed.cached_tokens:,} / {self.healed.total_tokens:,}" if self.healed else None,
            )
        )
        lines.append(
            _row(
                "Estimated Input Cost",
                f"${self.candidate.actual_cost_usd:.6f}",
                f"${self.baseline.actual_cost_usd:.6f}" if self.baseline else None,
                f"${self.healed.actual_cost_usd:.6f}" if self.healed else None,
            )
        )
        lines.append(
            _row(
                "Cache Savings",
                f"${self.candidate.saved_usd:.6f}",
                f"${self.baseline.saved_usd:.6f}" if self.baseline else None,
                f"${self.healed.saved_usd:.6f}" if self.healed else None,
            )
        )
        lines.append(
            _row(
                "Lint Errors / Warnings",
                f"{self.candidate.lint_errors} / {self.candidate.lint_warnings}",
                f"{self.baseline.lint_errors} / {self.baseline.lint_warnings}" if self.baseline else None,
                f"{self.healed.lint_errors} / {self.healed.lint_warnings}" if self.healed else None,
            )
        )

        if self.baseline is not None:
            lines.append("")
            delta_str = (
                f"{self.cost_delta_pct:+.1f}% (${self.cost_delta_usd:+.6f})"
                if self.cost_delta_pct is not None and self.cost_delta_usd is not None
                else "n/a"
            )
            hit_delta = f"{self.hit_ratio_delta * 100:+.1f} pp" if self.hit_ratio_delta is not None else "n/a"
            lines.append(f"- **Delta vs Baseline**: Cost `{delta_str}` | Cache Hit `{hit_delta}`")
            if self.prefix_diverged_at is not None:
                lines.append(
                    f"- **First Prefix Divergence**: block index `{self.prefix_diverged_at}`"
                    + (f" ({self.prefix_divergence_reason})" if self.prefix_divergence_reason else "")
                )

        if self.healed is not None and self.healed.actual_cost_usd < self.candidate.actual_cost_usd:
            recoverable = self.candidate.actual_cost_usd - self.healed.actual_cost_usd
            lines.append(
                f"- **Auto-Heal Opportunity**: Enabling `ctxir` auto-heal lifts hit ratio to "
                f"**{self.healed.hit_ratio * 100:.1f}%** and saves an additional **${recoverable:.6f}** on this trace."
            )

        if self.violations:
            lines.append("")
            lines.append("### Gate Violations")
            for v in self.violations:
                lines.append(f"- {v}")

        if self.findings:
            lines.append("")
            lines.append("### Lint Findings")
            for f in self.findings[:10]:
                lines.append(
                    f"- **[{f['severity'].upper()}] `{f['code']}`**: {f['message']}"
                    + (f" — *{f['suggestion']}*" if f.get("suggestion") else "")
                )

        lines.append("")
        lines.append("<!-- ctxir-gate-report -->")
        return "\n".join(lines)


def _measure_frames(
    frames: Sequence[ContextFrame],
    pricing: PricingModel,
    capacity_tokens: int,
) -> tuple[GateMetrics, list[dict[str, Any]]]:
    if not frames:
        raise ValueError("frames must not be empty")
    sim = PrefixCacheSimulator(capacity_tokens=capacity_tokens, pricing=pricing)
    summary = sim.eval_batch(list(frames))

    findings_dicts: list[dict[str, Any]] = []
    lint_errors = 0
    lint_warnings = 0

    if len(frames) == 1:
        rep = frames[0].lint()
        raw_findings = rep.findings
    else:
        rep = lint_sequence(list(frames))
        raw_findings = rep.findings

    for f in raw_findings:
        sev = str(f.severity).lower()
        if sev == "error":
            lint_errors += 1
        elif sev == "warning":
            lint_warnings += 1
        findings_dicts.append(
            {
                "code": f.code,
                "severity": sev,
                "block_id": f.block_id,
                "stratum": f.stratum,
                "message": f.message,
                "suggestion": f.suggestion,
            }
        )

    final_hash = frames[-1].stable_prefix_hash() or frames[-1].root_prefix_hash() or ""
    metrics = GateMetrics(
        turns=summary.total_requests,
        total_tokens=summary.total_tokens,
        cached_tokens=summary.total_cached_tokens,
        hit_ratio=summary.overall_hit_ratio,
        actual_cost_usd=summary.total_actual_cost_usd,
        uncached_cost_usd=summary.total_uncached_cost_usd,
        saved_usd=summary.total_saved_usd,
        lint_errors=lint_errors,
        lint_warnings=lint_warnings,
        prefix_hash_final=final_hash,
    )
    return metrics, findings_dicts


def evaluate_gate(
    candidate_frames: Sequence[ContextFrame],
    *,
    baseline_frames: Sequence[ContextFrame] | None = None,
    healed_frames: Sequence[ContextFrame] | None = None,
    pricing: str = "anthropic",
    capacity_tokens: int = 500_000,
    thresholds: GateThresholds | None = None,
) -> GateReport:
    """Run `ctxir-gate` evaluation on candidate frames against optional baseline & thresholds."""
    policy = thresholds or GateThresholds()
    pricing_model = _pricing_model(pricing)

    cand_metrics, cand_findings = _measure_frames(candidate_frames, pricing_model, capacity_tokens)
    base_metrics: GateMetrics | None = None
    healed_metrics: GateMetrics | None = None
    cost_delta_usd: float | None = None
    cost_delta_pct: float | None = None
    hit_ratio_delta: float | None = None
    prefix_diverged_at: int | None = None
    prefix_divergence_reason: str | None = None

    if baseline_frames:
        base_metrics, _ = _measure_frames(baseline_frames, pricing_model, capacity_tokens)
        cost_delta_usd = cand_metrics.actual_cost_usd - base_metrics.actual_cost_usd
        if base_metrics.actual_cost_usd > 0.0:
            cost_delta_pct = (cost_delta_usd / base_metrics.actual_cost_usd) * 100.0
        else:
            cost_delta_pct = 0.0 if cost_delta_usd <= 0.0 else 100.0
        hit_ratio_delta = cand_metrics.hit_ratio - base_metrics.hit_ratio

        cmp = baseline_frames[-1].compare_prefix(candidate_frames[-1])
        div = cmp.first_divergence
        if div is not None:
            prefix_diverged_at = div.index
            prefix_divergence_reason = div.reason

    if healed_frames:
        healed_metrics, _ = _measure_frames(healed_frames, pricing_model, capacity_tokens)

    violations: list[str] = []
    if cand_metrics.hit_ratio + 1e-9 < policy.min_hit_ratio:
        violations.append(
            f"KV-cache hit ratio {cand_metrics.hit_ratio * 100:.1f}% is below minimum threshold "
            f"{policy.min_hit_ratio * 100:.1f}%"
        )
    if (
        policy.max_cost_increase_pct is not None
        and cost_delta_pct is not None
        and cost_delta_pct > policy.max_cost_increase_pct + 1e-9
    ):
        violations.append(
            f"Estimated input cost increased by {cost_delta_pct:+.1f}% vs baseline "
            f"(max allowed: +{policy.max_cost_increase_pct:.1f}%)"
        )
    if policy.max_lint_errors is not None and cand_metrics.lint_errors > policy.max_lint_errors:
        violations.append(
            f"Found {cand_metrics.lint_errors} cache-busting lint error(s) "
            f"(max allowed: {policy.max_lint_errors})"
        )

    return GateReport(
        passed=len(violations) == 0,
        pricing_profile=pricing.strip().lower(),
        candidate=cand_metrics,
        baseline=base_metrics,
        healed=healed_metrics,
        cost_delta_usd=cost_delta_usd,
        cost_delta_pct=cost_delta_pct,
        hit_ratio_delta=hit_ratio_delta,
        prefix_diverged_at=prefix_diverged_at,
        prefix_divergence_reason=prefix_divergence_reason,
        violations=violations,
        findings=cand_findings,
    )
