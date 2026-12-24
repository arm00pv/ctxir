"""Phase 37 tests: ctxir-flow parallel DAG fan-out, run_async, and OS package manager manifests."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

from ctxir import (
    ContextFrame,
    FlowParallelGroup,
    GateThresholds,
    PrefixFlow,
    ToolDef,
    evaluate_gate,
)


def _build_large_root() -> ContextFrame:
    sys_prompt = (
        "You are a multi-agent engineering system enforcing deterministic KV-cache "
        "prefix stability, canonical schemas, and strict FinOps governance. "
    ) * 60
    return (
        ContextFrame()
        .with_pinned_prefix("fleet-policy", sys_prompt)
        .with_tool_set(
            "core-tools",
            [ToolDef("check_slo", "Check service SLO", {"type": "object", "properties": {}})],
        )
        .with_memory_slice("topology", "Multi-replica proxy cluster on port 8787.")
    )


def test_ctxir_flow_sync_parallel_group_deterministic_merge_and_prefix_reuse() -> None:
    root = _build_large_root()
    flow = PrefixFlow(root, pricing="anthropic", max_steps=10)

    @flow.agent("intake", role_prompt="Normalize request.", next_agent="review_fanout")
    def intake(frame: ContextFrame, state) -> str:
        return f"NORMALIZED: {state.user_input}"

    @flow.agent("sec_review", role_prompt="Check security invariants.")
    def sec_review(frame: ContextFrame, state) -> dict[str, object]:
        time.sleep(0.03)  # finish second to prove merge order follows declared order
        return {"output": "SEC_PASS", "sec_ok": True}

    @flow.agent("cost_review", role_prompt="Check FinOps budget impact.")
    def cost_review(frame: ContextFrame, state) -> dict[str, object]:
        return {"output": "COST_PASS", "cost_ok": True}

    flow.add_parallel(
        FlowParallelGroup(
            name="review_fanout",
            agents=("sec_review", "cost_review"),
            next_agent="synthesizer",
            max_workers=2,
        )
    )

    @flow.agent("synthesizer", role_prompt="Merge parallel review results.", next_agent=None)
    def synthesizer(frame: ContextFrame, state) -> str:
        assert state.artifacts["sec_ok"] is True
        assert state.artifacts["cost_ok"] is True
        return f"SHIP_READY | {state.step_outputs['review_fanout']}"

    res = flow.run("intake", "Deploy v1.13.0 multi-region")
    assert not res.halted_by_budget
    assert res.all_root_prefixes_preserved is True
    assert [s.agent_name for s in res.steps] == ["intake", "sec_review", "cost_review", "synthesizer"]
    # Deterministic merge order: sec_review first even though cost_review finished faster!
    assert res.final_output.index("[sec_review]: SEC_PASS") < res.final_output.index("[cost_review]: COST_PASS")
    assert res.steps[1].prefix_hit_ratio > 0.85
    assert res.steps[2].prefix_hit_ratio > 0.85
    assert res.steps[3].prefix_hit_ratio > 0.85
    assert res.overall_hit_ratio > 0.65

    gate = evaluate_gate(
        res.frames,
        pricing="anthropic",
        thresholds=GateThresholds(min_hit_ratio=0.6, max_lint_errors=0),
    )
    assert gate.passed is True


def test_ctxir_flow_run_async_parallel_dag() -> None:
    root = _build_large_root()
    flow = PrefixFlow(root, pricing="openai", max_steps=8)

    @flow.agent("branch_a", role_prompt="Async analyzer A.")
    async def branch_a(frame: ContextFrame, state) -> dict[str, object]:
        await asyncio.sleep(0.02)
        return {"output": "A_DONE", "a": 1}

    @flow.agent("branch_b", role_prompt="Async analyzer B.")
    async def branch_b(frame: ContextFrame, state) -> dict[str, object]:
        await asyncio.sleep(0.005)
        return {"output": "B_DONE", "b": 2}

    flow.add_parallel(
        FlowParallelGroup(
            name="async_fanout",
            agents=("branch_a", "branch_b"),
            next_agent="finalizer",
        )
    )

    @flow.agent("finalizer", role_prompt="Async finalizer.", next_agent=None)
    async def finalizer(frame: ContextFrame, state) -> str:
        return f"MERGED({state.artifacts['a']}+{state.artifacts['b']}): {state.step_outputs['async_fanout']}"

    res = asyncio.run(flow.run_async("async_fanout", "Run async DAG"))
    assert res.all_root_prefixes_preserved is True
    assert [s.agent_name for s in res.steps] == ["branch_a", "branch_b", "finalizer"]
    assert res.final_output.index("[branch_a]: A_DONE") < res.final_output.index("[branch_b]: B_DONE")
    assert res.steps[1].prefix_hit_ratio > 0.85
    assert res.steps[2].prefix_hit_ratio > 0.85


def test_package_manager_manifests_and_generator_cli(tmp_path: Path) -> None:
    import ctxir

    root = Path(__file__).resolve().parents[2]
    ver = ctxir.__version__

    # 1. Verify committed manifests exist and carry valid semver + 64-char SHA-256 hashes
    brew = (root / "packaging" / "homebrew" / "ctxir.rb").read_text(encoding="utf-8")
    assert 'version "1.' in brew
    assert "ctxir-bins-linux-x86_64.tar.gz" in brew

    scoop = json.loads((root / "packaging" / "scoop" / "ctxir.json").read_text(encoding="utf-8"))
    assert scoop["version"].startswith("1.")
    assert "ctxir.exe" in scoop["bin"] and "ctxir-proxy.exe" in scoop["bin"]
    assert len(scoop["architecture"]["64bit"]["hash"]) == 64

    winget = (root / "packaging" / "winget" / "arm00pv.ctxir.yaml").read_text(encoding="utf-8")
    assert "PackageIdentifier: arm00pv.ctxir" in winget
    assert "PackageVersion: 1." in winget

    aur = (root / "packaging" / "aur" / "PKGBUILD").read_text(encoding="utf-8")
    assert "pkgname=ctxir-bin" in aur and "pkgver=1." in aur

    metainfo = (
        root / "packaging" / "flatpak" / "io.github.arm00pv.CtxirDesk.metainfo.xml"
    ).read_text(encoding="utf-8")
    assert "<id>io.github.arm00pv.CtxirDesk</id>" in metainfo

    # 2. Verify generator script works cleanly from a SHA256SUMS.txt file
    sums = tmp_path / "SHA256SUMS.txt"
    sums.write_text(
        "aaaa" * 16 + "  ctxir-bins-linux-x86_64.tar.gz\n"
        + "bbbb" * 16 + "  ctxir-bins-windows-x86_64.zip\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "generate_manifests.py"),
            "--version",
            "1.14.0",
            "--checksums-file",
            str(sums),
            "--out-dir",
            str(out_dir),
        ],
        check=True,
    )
    gen_scoop = json.loads((out_dir / "scoop" / "ctxir.json").read_text(encoding="utf-8"))
    assert gen_scoop["version"] == "1.14.0"
    assert gen_scoop["architecture"]["64bit"]["hash"] == "bbbb" * 16
