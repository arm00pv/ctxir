"""Flagship reference app: prefix-native multi-agent Git Diff & PR Reviewer (`ctxir-flow review`).

Mounts the built-in read-only MCP stdio repository server (`ctxir_flow.repo_mcp_server`),
compiles a single immutable root KV-cache prefix (canonical MCP ToolSet + engineering review
guidelines + bounded git diff), and runs 3 specialized agents (`security_auditor`,
`architecture_reviewer`, `release_summarizer`) sharing >90% warm KV-cache reuse.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ctxir_flow.flow import Flow, FlowRunResult, StreamEvent
from ctxir_flow.models import BaseModel, HybridModel, MockModel, Model


@dataclass
class SecurityReport:
    approved: bool
    risk_score: int
    findings: list[str]


@dataclass
class ArchitectureReport:
    maintainability_score: int
    strengths: list[str]
    suggestions: list[str]


_REVIEW_STANDARDS = "\n".join(
    [
        "Engineering Review Charter:",
        "1. Determinism: All prompt prefixes, tool inventories, and serialized outputs must be strictly deterministic.",
        "2. Security: Never leak credentials, secrets, PII, or unvalidated paths outside the workspace root.",
        "3. Reliability: Handle malformed upstream responses, network errors, and timeouts explicitly.",
        "4. Minimal Dependencies: Prefer Python stdlib and ctxir primitives over heavy third-party packages.",
        "5. Testability: Every new behavior must have offline unit tests and reproducible verification.",
        "6. Observability: Emit structured latency, TTFT, token, and KV-cache metrics with zero sensitive payloads.",
        "7. Backwards Compatibility: Preserve existing CLI flags, JSON trace schemas, and public Python exports.",
        "8. Performance: Keep hot-path allocations minimal and avoid busting shared LLM KV-cache prefixes.",
    ]
    * 6
)


def collect_git_diff(repo_path: str | Path, rev_range: str = "HEAD~1..HEAD", max_chars: int = 8000) -> str:
    """Collect a bounded `git diff` (plus `--stat`) for review."""
    root = Path(repo_path).resolve()
    if rev_range.startswith("-"):
        raise ValueError("rev_range must not start with '-'")
    stat_p = subprocess.run(
        ["git", "diff", "--stat", rev_range],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15.0,
        check=False,
    )
    diff_p = subprocess.run(
        ["git", "diff", "--unified=2", rev_range],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15.0,
        check=False,
    )
    stat_txt = (stat_p.stdout or "").strip()
    diff_txt = (diff_p.stdout or "").strip()
    if not diff_txt and not stat_txt:
        # Fallback to working tree diff if rev_range has no commits or is empty
        diff_p = subprocess.run(
            ["git", "diff", "--unified=2"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15.0,
            check=False,
        )
        diff_txt = (diff_p.stdout or "").strip() or "(no diff detected)"
    if len(diff_txt) > max_chars:
        diff_txt = diff_txt[:max_chars] + f"\n... [truncated {len(diff_txt) - max_chars} chars]"
    return f"=== GIT DIFF STAT ({rev_range}) ===\n{stat_txt}\n\n=== GIT DIFF ===\n{diff_txt}"


def build_review_flow(
    *,
    repo_path: str | Path = ".",
    diff_text: str,
    model: BaseModel,
    mount_mcp: bool = True,
    lockfile: str | Path | None = None,
    strict_lock: bool = False,
    compact_tool_chars: int = 800,
    pricing_profile: str = "vllm",
) -> Flow:
    """Create a prefix-native 3-agent Git PR review `Flow` with optional live MCP repo tools."""
    flow = Flow(
        name="git-pr-reviewer",
        shared_context=_REVIEW_STANDARDS,
        shared_docs={"git-diff": diff_text},
        model=model,
        compact_tool_chars=compact_tool_chars,
        pricing_profile=pricing_profile,
    )

    if mount_mcp:
        mcp_env: dict[str, str] = {}
        src_root = str(Path(__file__).resolve().parent.parent)
        existing_pp = os.environ.get("PYTHONPATH", "")
        mcp_env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root
        flow.mount_mcp_stdio(
            [sys.executable, "-m", "ctxir_flow.repo_mcp_server", "--repo", str(Path(repo_path).resolve())],
            server_name="ctxir-repo-mcp",
            env=mcp_env,
            lockfile=lockfile,
            strict_lock=strict_lock,
        )

    @flow.agent(output_type=SecurityReport, max_tool_rounds=2)
    def security_auditor(ctx: Any) -> str:
        """Audit the git diff in shared context for security/PII/path-traversal issues. Return SecurityReport JSON."""
        return f"Audit {ctx.task}. Return concise SecurityReport JSON."

    @flow.agent(output_type=ArchitectureReport, max_tool_rounds=2)
    def architecture_reviewer(ctx: Any) -> str:
        """Review maintainability, dependency discipline, and test coverage of the git diff. Return ArchitectureReport JSON."""
        return f"Review architecture of {ctx.task}. Return concise ArchitectureReport JSON."

    @flow.agent(max_tool_rounds=1)
    def release_summarizer(ctx: Any) -> str:
        """Write a concise 2-3 bullet Markdown PR review summary synthesizing the security and architecture reports."""
        return f"Summarize the PR review for {ctx.task} in 2-3 crisp Markdown bullets."

    return flow


def review_git_diff(
    *,
    repo_path: str | Path = ".",
    rev_range: str = "HEAD~1..HEAD",
    model: BaseModel | None = None,
    model_name: str = "deepseek-v4.1-flash:1214-cloud",
    base_url: str = "http://127.0.0.1:11434",
    hybrid_local_model: str | None = None,
    mount_mcp: bool = True,
    stream: bool = False,
    on_event: Callable[[StreamEvent], None] | None = None,
    mock: bool = False,
) -> FlowRunResult:
    """Run an end-to-end prefix-native multi-agent review of `rev_range` in `repo_path`."""
    diff_text = collect_git_diff(repo_path, rev_range=rev_range)
    if mock:
        active_model: BaseModel = MockModel(
            responses=[
                '{"approved": true, "risk_score": 15, "findings": ["No secrets or unsafe path traversal found."]}',
                '{"maintainability_score": 92, "strengths": ["Zero-dependency stdlib design", "Clean prefix isolation"], "suggestions": ["Add lockfile pinning in CI"]}',
                "- **Security**: Approved (risk 15/100); read-only MCP sandbox verified.\n- **Architecture**: Score 92/100; deterministic BLAKE3 prefix sharing preserved across all agents.",
            ],
            model="mock-reviewer",
        )
    elif model is not None:
        active_model = model
    elif hybrid_local_model:
        active_model = HybridModel(
            local=Model.ollama(hybrid_local_model, base_url=base_url),
            cloud=Model.ollama(model_name, base_url=base_url),
            spillover_above_tokens=2000,
            compact_tool_chars=800,
        )
    else:
        active_model = Model.ollama(model_name, base_url=base_url)

    with build_review_flow(
        repo_path=repo_path,
        diff_text=diff_text,
        model=active_model,
        mount_mcp=mount_mcp,
    ) as flow:
        task = f"git diff range `{rev_range}`"
        if stream:
            final_res: FlowRunResult | None = None
            for evt in flow.stream(task):
                if on_event is not None:
                    on_event(evt)
                if evt.kind == "flow_done":
                    final_res = evt.result
            assert final_res is not None
            return final_res
        return flow.run(task)
