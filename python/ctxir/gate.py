"""ctxir-gate: Cache-Aware Prompt & Cost Regression CI Gate.

Evaluates multi-turn ContextFrame snapshots or OpenAI/Anthropic message traces
(JSON or JSONL) for KV-cache prefix stability, lint regressions, USD cost deltas
against a baseline trace, and recoverable auto-heal savings, emitting CI-ready
exit codes, structured JSON, and GitHub Pull Request Markdown reports.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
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


def _pricing_model(
    name: str | PricingModel,
    *,
    input_per_million_usd: float | None = None,
    cached_input_per_million_usd: float | None = None,
    cache_write_per_million_usd: float | None = None,
    min_cache_tokens: int = 16,
) -> tuple[PricingModel, str]:
    if isinstance(name, PricingModel):
        return name, "custom"
    if input_per_million_usd is not None:
        cached = (
            cached_input_per_million_usd
            if cached_input_per_million_usd is not None
            else input_per_million_usd * 0.1
        )
        return (
            PricingModel(
                input_per_million_usd=input_per_million_usd,
                cached_input_per_million_usd=cached,
                cache_write_per_million_usd=cache_write_per_million_usd,
                min_cache_tokens=min_cache_tokens,
            ),
            f"custom(${input_per_million_usd:.2f}/${cached:.2f}/M)",
        )
    key = name.strip().lower()
    if key == "vllm":
        return PricingModel.vllm_cluster(), "vllm"
    if key == "openai":
        return PricingModel.openai_like(), "openai"
    if key == "anthropic":
        return PricingModel.anthropic_like(), "anthropic"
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

    def to_junit_xml(self, *, suite_name: str = "ctxir-gate", case_name: str = "trace") -> str:
        """Render a standard JUnit XML document for GitHub Checks, GitLab CI, and Jenkins."""
        suite = ET.Element(
            "testsuite",
            attrib={
                "name": suite_name,
                "tests": "1",
                "failures": "0" if self.passed else "1",
                "errors": "0",
            },
        )
        tc = ET.SubElement(
            suite,
            "testcase",
            attrib={
                "classname": suite_name,
                "name": case_name,
            },
        )
        if not self.passed:
            fail = ET.SubElement(
                tc,
                "failure",
                attrib={"message": "; ".join(self.violations) or "ctxir-gate threshold violation"},
            )
            fail.text = self.to_markdown()
        return ET.tostring(suite, encoding="unicode", xml_declaration=True)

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
    pricing: str | PricingModel = "anthropic",
    input_per_million_usd: float | None = None,
    cached_input_per_million_usd: float | None = None,
    cache_write_per_million_usd: float | None = None,
    min_cache_tokens: int = 16,
    capacity_tokens: int = 500_000,
    thresholds: GateThresholds | None = None,
) -> GateReport:
    """Run `ctxir-gate` evaluation on candidate frames against optional baseline & thresholds."""
    policy = thresholds or GateThresholds()
    pricing_model, pricing_label = _pricing_model(
        pricing,
        input_per_million_usd=input_per_million_usd,
        cached_input_per_million_usd=cached_input_per_million_usd,
        cache_write_per_million_usd=cache_write_per_million_usd,
        min_cache_tokens=min_cache_tokens,
    )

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
        pricing_profile=pricing_label,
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


@dataclass(frozen=True)
class GateSuiteCase:
    """Single named trace suite evaluated by [`evaluate_gate_suite`]."""

    name: str
    candidate: str
    baseline: str | None = None
    pricing: str = "anthropic"
    input_per_million_usd: float | None = None
    cached_input_per_million_usd: float | None = None
    cache_write_per_million_usd: float | None = None
    min_cache_tokens: int = 16
    min_hit_ratio: float = 0.0
    max_cost_increase_pct: float | None = None
    max_lint_errors: int | None = 0
    auto_heal: bool = False
    compare_healed: bool = True


@dataclass(frozen=True)
class GateSuiteReport:
    """Aggregated multi-suite report across a directory or `ctxir-gate.json` config."""

    passed: bool
    total_cases: int
    passed_cases: int
    failed_cases: int
    total_candidate_cost_usd: float
    total_saved_usd: float
    cases: dict[str, GateReport]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "failed_cases": self.failed_cases,
            "total_candidate_cost_usd": self.total_candidate_cost_usd,
            "total_saved_usd": self.total_saved_usd,
            "cases": {name: rep.to_dict() for name, rep in self.cases.items()},
        }

    def to_markdown(self) -> str:
        icon = "✅" if self.passed else "❌"
        badge = "PASS" if self.passed else "FAIL"
        lines = [
            f"## {icon} `ctxir-gate` Multi-Suite Report: **{badge}** ({self.passed_cases}/{self.total_cases} passed)",
            "",
            "| Suite | Status | Hit Ratio | Cost (USD) | Saved (USD) | Lint Errors | Violations |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for name, rep in self.cases.items():
            st = "PASS" if rep.passed else "FAIL"
            v_str = "; ".join(rep.violations) if rep.violations else "—"
            lines.append(
                f"| `{name}` | **{st}** | {rep.candidate.hit_ratio * 100:.1f}% | "
                f"${rep.candidate.actual_cost_usd:.6f} | ${rep.candidate.saved_usd:.6f} | "
                f"{rep.candidate.lint_errors} | {v_str} |"
            )
        lines.append("")
        lines.append(
            f"**Totals**: Candidate Cost `${self.total_candidate_cost_usd:.6f}` | "
            f"Cache Savings `${self.total_saved_usd:.6f}`"
        )
        lines.append("")
        lines.append("<!-- ctxir-gate-suite-report -->")
        return "\n".join(lines)

    def to_junit_xml(self, *, suite_name: str = "ctxir-gate") -> str:
        suite = ET.Element(
            "testsuite",
            attrib={
                "name": suite_name,
                "tests": str(self.total_cases),
                "failures": str(self.failed_cases),
                "errors": "0",
            },
        )
        for name, rep in self.cases.items():
            tc = ET.SubElement(suite, "testcase", attrib={"classname": suite_name, "name": name})
            if not rep.passed:
                fail = ET.SubElement(
                    tc,
                    "failure",
                    attrib={"message": "; ".join(rep.violations) or "ctxir-gate failure"},
                )
                fail.text = rep.to_markdown()
        return ET.tostring(suite, encoding="unicode", xml_declaration=True)


def load_gate_suite_config(config_path: str | Path) -> list[GateSuiteCase]:
    """Load named gate suites from a `ctxir-gate.json` config file (paths resolved relative to file)."""
    path = Path(config_path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    defaults = raw.get("defaults") if isinstance(raw.get("defaults"), dict) else {}
    entries = raw.get("suites")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{config_path} must define a non-empty 'suites' array")

    def _resolve(rel: str | None) -> str | None:
        if not rel:
            return None
        p = Path(rel)
        return str(p if p.is_absolute() else (path.parent / p))

    cases: list[GateSuiteCase] = []
    for item in entries:
        if not isinstance(item, dict) or not item.get("name") or not item.get("candidate"):
            raise ValueError("Each suite entry must specify 'name' and 'candidate'")
        merged = {**defaults, **item}
        cases.append(
            GateSuiteCase(
                name=str(merged["name"]),
                candidate=str(_resolve(str(merged["candidate"]))),
                baseline=_resolve(merged.get("baseline")),
                pricing=str(merged.get("pricing", "anthropic")),
                input_per_million_usd=merged.get("input_per_million_usd"),
                cached_input_per_million_usd=merged.get("cached_input_per_million_usd"),
                cache_write_per_million_usd=merged.get("cache_write_per_million_usd"),
                min_cache_tokens=int(merged.get("min_cache_tokens", 16)),
                min_hit_ratio=float(merged.get("min_hit_ratio", 0.0)),
                max_cost_increase_pct=merged.get("max_cost_increase_pct"),
                max_lint_errors=merged.get("max_lint_errors", 0),
                auto_heal=bool(merged.get("auto_heal", False)),
                compare_healed=bool(merged.get("compare_healed", True)),
            )
        )
    return cases


def discover_gate_suite_dir(
    candidate_dir: str | Path,
    *,
    baseline_dir: str | Path | None = None,
    pricing: str = "anthropic",
    min_hit_ratio: float = 0.0,
    max_cost_increase_pct: float | None = None,
    max_lint_errors: int | None = 0,
    auto_heal: bool = False,
    compare_healed: bool = True,
) -> list[GateSuiteCase]:
    """Auto-discover all `.json` and `.jsonl` trace files inside `candidate_dir`."""
    cdir = Path(candidate_dir)
    bdir = Path(baseline_dir) if baseline_dir else None
    files = sorted(
        p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in (".json", ".jsonl")
    )
    if not files:
        raise ValueError(f"No .json or .jsonl trace files found under {candidate_dir}")
    cases: list[GateSuiteCase] = []
    for f in files:
        rel = f.relative_to(cdir)
        base_match = (bdir / rel) if (bdir and (bdir / rel).is_file()) else None
        cases.append(
            GateSuiteCase(
                name=rel.as_posix(),
                candidate=str(f),
                baseline=str(base_match) if base_match else None,
                pricing=pricing,
                min_hit_ratio=min_hit_ratio,
                max_cost_increase_pct=max_cost_increase_pct,
                max_lint_errors=max_lint_errors,
                auto_heal=auto_heal,
                compare_healed=compare_healed,
            )
        )
    return cases


def evaluate_gate_suite(
    cases: Sequence[GateSuiteCase],
    *,
    capacity_tokens: int = 500_000,
) -> GateSuiteReport:
    """Evaluate a sequence of [`GateSuiteCase`]s and aggregate pass/fail & USD totals."""
    if not cases:
        raise ValueError("cases must not be empty")
    reports: dict[str, GateReport] = {}
    total_cost = 0.0
    total_saved = 0.0
    passed_count = 0

    for case in cases:
        cand = load_gate_frames(case.candidate, auto_heal=case.auto_heal)
        base = load_gate_frames(case.baseline, auto_heal=case.auto_heal) if case.baseline else None
        healed = load_gate_frames(case.candidate, auto_heal=True) if case.compare_healed else None
        rep = evaluate_gate(
            cand,
            baseline_frames=base,
            healed_frames=healed,
            pricing=case.pricing,
            input_per_million_usd=case.input_per_million_usd,
            cached_input_per_million_usd=case.cached_input_per_million_usd,
            cache_write_per_million_usd=case.cache_write_per_million_usd,
            min_cache_tokens=case.min_cache_tokens,
            capacity_tokens=capacity_tokens,
            thresholds=GateThresholds(
                min_hit_ratio=case.min_hit_ratio,
                max_cost_increase_pct=case.max_cost_increase_pct,
                max_lint_errors=case.max_lint_errors,
            ),
        )
        reports[case.name] = rep
        total_cost += rep.candidate.actual_cost_usd
        total_saved += rep.candidate.saved_usd
        if rep.passed:
            passed_count += 1

    total = len(cases)
    failed = total - passed_count
    return GateSuiteReport(
        passed=failed == 0,
        total_cases=total,
        passed_cases=passed_count,
        failed_cases=failed,
        total_candidate_cost_usd=total_cost,
        total_saved_usd=total_saved,
        cases=reports,
    )
