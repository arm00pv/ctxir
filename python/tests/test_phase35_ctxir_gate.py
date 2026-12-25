"""Phase 35 tests: ctxir-gate CI regression engine, CLI, GitHub Action, and /internal/ gitignore."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from ctxir import GateThresholds, evaluate_gate, load_gate_frames


def _make_trace_jsonl(path: Path, *, volatile_prefix: bool) -> None:
    # Realistic >1,024-token system prompt so Anthropic/OpenAI min-cacheable thresholds activate
    stable_sys = (
        "You are a senior systems architect enforcing deterministic KV-cache stability, "
        "canonical JSON schemas, and multi-tenant FinOps governance across production agents. "
    ) * 55
    turns = []
    history = []
    for i in range(4):
        sys_text = (
            f"{stable_sys}\nrequest_id: req-bust-{i}\ntimestamp: 2026-12-24T12:00:0{i}Z"
            if volatile_prefix
            else stable_sys
        )
        history = [*history, {"role": "user", "content": f"Step {i}: analyze prefix reuse"}]
        turns.append({"messages": [{"role": "system", "content": sys_text}, *history]})
        history = [*history, {"role": "assistant", "content": f"Completed step {i}."}]
    path.write_text("\n".join(json.dumps(t) for t in turns) + "\n", encoding="utf-8")


def test_ctxir_gate_detects_cache_bust_regression_and_auto_heal_opportunity(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.jsonl"
    broken_path = tmp_path / "candidate_broken.jsonl"
    _make_trace_jsonl(baseline_path, volatile_prefix=False)
    _make_trace_jsonl(broken_path, volatile_prefix=True)

    base_frames = load_gate_frames(baseline_path, auto_heal=False)
    broken_frames = load_gate_frames(broken_path, auto_heal=False)
    healed_frames = load_gate_frames(broken_path, auto_heal=True)

    # 1. Broken candidate vs clean baseline must FAIL gate and report recoverable savings
    fail_report = evaluate_gate(
        broken_frames,
        baseline_frames=base_frames,
        healed_frames=healed_frames,
        pricing="anthropic",
        thresholds=GateThresholds(
            min_hit_ratio=0.5,
            max_cost_increase_pct=10.0,
            max_lint_errors=0,
        ),
    )
    assert not fail_report.passed
    assert fail_report.candidate.hit_ratio < 0.2
    assert fail_report.baseline is not None and fail_report.baseline.hit_ratio > 0.6
    assert fail_report.healed is not None and fail_report.healed.hit_ratio > 0.6
    assert fail_report.cost_delta_pct is not None and fail_report.cost_delta_pct > 20.0
    assert fail_report.prefix_diverged_at == 0
    assert len(fail_report.violations) >= 2

    md = fail_report.to_markdown()
    assert "**FAIL**" in md
    assert "Auto-Heal Opportunity" in md
    assert "ctxir-gate-report" in md

    # 2. Clean candidate vs clean baseline must PASS gate
    pass_report = evaluate_gate(
        base_frames,
        baseline_frames=base_frames,
        pricing="anthropic",
        thresholds=GateThresholds(min_hit_ratio=0.5, max_cost_increase_pct=5.0, max_lint_errors=0),
    )
    assert pass_report.passed
    assert pass_report.violations == []
    assert "**PASS**" in pass_report.to_markdown()


def test_ctxir_gate_cli_exit_codes_and_markdown_output(tmp_path: Path) -> None:
    baseline_path = tmp_path / "base.jsonl"
    broken_path = tmp_path / "broken.jsonl"
    report_md = tmp_path / "gate.md"
    _make_trace_jsonl(baseline_path, volatile_prefix=False)
    _make_trace_jsonl(broken_path, volatile_prefix=True)

    # Broken trace fails with exit code 1 and writes Markdown report
    res_fail = subprocess.run(
        [
            sys.executable,
            "-m",
            "ctxir",
            "gate",
            str(broken_path),
            "--baseline",
            str(baseline_path),
            "--pricing",
            "anthropic",
            "--min-hit-ratio",
            "0.5",
            "--max-cost-increase-pct",
            "10",
            "--compare-healed",
            "--markdown-out",
            str(report_md),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_fail.returncode == 1
    payload = json.loads(res_fail.stdout)
    assert payload["passed"] is False
    assert report_md.exists() and "**FAIL**" in report_md.read_text(encoding="utf-8")

    # Same trace with --auto-heal passes with exit code 0
    res_pass = subprocess.run(
        [
            sys.executable,
            "-m",
            "ctxir",
            "gate",
            str(broken_path),
            "--baseline",
            str(baseline_path),
            "--pricing",
            "anthropic",
            "--min-hit-ratio",
            "0.5",
            "--max-cost-increase-pct",
            "20",
            "--auto-heal",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_pass.returncode == 0
    assert json.loads(res_pass.stdout)["passed"] is True


def test_ctxir_gate_github_action_and_internal_gitignore() -> None:
    root = Path(__file__).resolve().parents[2]
    action_yml = (root / "actions" / "ctxir-gate" / "action.yml").read_text(encoding="utf-8")
    runner_py = (root / "actions" / "ctxir-gate" / "gate_runner.py").read_text(encoding="utf-8")
    assert 'using: "composite"' in action_yml
    assert "gate_runner.py" in action_yml
    assert '"ctxir"' in runner_py and '"gate"' in runner_py
    assert "GITHUB_STEP_SUMMARY" in action_yml
    assert "gh pr comment" in action_yml

    gitignore = (root / ".gitignore").read_text(encoding="utf-8")
    assert "/internal/" in gitignore
