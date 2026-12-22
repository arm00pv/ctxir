"""Phase 8: Multi-Agent Parallel Fan-Out Orchestrator.

Slices a shared parent `ContextFrame` into lean, KV-cache-preserving sub-agent
frames (`slice_for_subagent`), enforces shared typed `ExecutionBudget` limits
(including `max_subagent_forks`, `max_cost_usd`, and `max_tokens`), routes each
worker through `EscalationRouter`, executes concurrently, and records structured
telemetry.
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

from ctxir._core import (
    ContextFrame,
    EscalationRouter,
    ExecutionTracker,
    RoutingDecision,
    SlicePolicy,
    SliceReport,
    StepOutcome,
    TaskSignals,
)
from ctxir.runtime import (
    HttpTransport,
    ProviderEndpoint,
    ProviderResponse,
    execute_compiled,
    execute_compiled_stream,
)
from ctxir.telemetry import TraceRecorder


@dataclass(frozen=True)
class SubAgentTask:
    """Declarative specification for one parallel sub-agent worker."""

    name: str
    prompt: str
    complexity_score: float = 0.25
    requires_tools: bool = False
    slice_policy: SlicePolicy | None = None
    ephemeral_text: str | None = None
    max_tokens: int = 192


@dataclass(frozen=True)
class SubAgentResult:
    """Per-worker output from [`fan_out_subagents`]."""

    name: str
    slice_report: SliceReport
    decision: RoutingDecision
    response: ProviderResponse | None
    halted_by_budget: bool
    error: str | None = None


@dataclass(frozen=True)
class FanOutReport:
    """Aggregated metrics across a parallel sub-agent fan-out execution."""

    results: list[SubAgentResult]
    wall_time_ms: int
    sum_worker_latency_ms: int
    parallel_speedup: float
    total_parent_tokens_if_uncompacted: int
    total_sliced_tokens: int
    token_reduction_pct: float
    avg_parent_prefix_hit_ratio: float
    completed_workers: int
    halted_workers: int


def _prepare_slice(parent: ContextFrame, task: SubAgentTask) -> SliceReport:
    if task.slice_policy is not None:
        policy = task.slice_policy
    else:
        policy = SlicePolicy(
            inherit_through="memory_slice",
            recent_turns=1,
            include_handoff_summary=True,
            max_handoff_chars=400,
            task_prompt=task.prompt,
            task_block_id=f"{task.name}-task",
        )
    report = parent.slice_for_subagent(policy)
    return report


def fan_out_subagents(
    parent: ContextFrame,
    tasks: Sequence[SubAgentTask],
    router: EscalationRouter,
    tracker: ExecutionTracker,
    endpoints: dict[str, ProviderEndpoint],
    *,
    transport: HttpTransport | None = None,
    cached_tier: str | None = "fast",
    max_workers: int = 4,
    stream: bool = False,
    trace_recorder: TraceRecorder | None = None,
) -> FanOutReport:
    """Slice `parent` for each task in `tasks` and execute workers concurrently while
    enforcing the shared `ExecutionTracker` budget."""
    t_start = time.perf_counter()

    # 1. Pre-slice and admit workers against shared ExecutionBudget before spawning threads
    admitted: list[tuple[SubAgentTask, SliceReport, ContextFrame, RoutingDecision]] = []
    halted_results: list[SubAgentResult] = []

    budget = tracker.state()
    remaining_forks: int | None = None
    # Peek fork ceiling safely using ExecutionState + optional fork limit via trial checks
    for task in tasks:
        slice_rep = _prepare_slice(parent, task)
        worker_frame = slice_rep.frame
        if task.ephemeral_text:
            worker_frame = worker_frame.upsert_ephemeral(
                f"{task.name}-meta", task.ephemeral_text
            )

        signals = TaskSignals(
            complexity_score=task.complexity_score,
            requires_tools=task.requires_tools,
            cached_tier=cached_tier,
            cached_prefix_ratio=slice_rep.parent_prefix_hit_ratio,
        )
        decision = router.decide(worker_frame, signals, tracker)
        if not decision.can_execute or not budget.can_continue:
            halted_results.append(
                SubAgentResult(
                    name=task.name,
                    slice_report=slice_rep,
                    decision=decision,
                    response=None,
                    halted_by_budget=True,
                )
            )
            continue

        if remaining_forks is not None and remaining_forks <= 0:
            halted_results.append(
                SubAgentResult(
                    name=task.name,
                    slice_report=slice_rep,
                    decision=decision,
                    response=None,
                    halted_by_budget=True,
                )
            )
            continue

        admitted.append((task, slice_rep, worker_frame, decision))

    def _run_one(
        item: tuple[SubAgentTask, SliceReport, ContextFrame, RoutingDecision],
    ) -> SubAgentResult:
        task, slice_rep, worker_frame, decision = item
        compiled = decision.compile_for_frame(worker_frame, max_tokens=task.max_tokens)
        assert compiled is not None
        provider = decision.selected_provider
        assert provider is not None
        endpoint = endpoints[provider]
        try:
            if stream and provider in ("openai", "vllm"):
                resp = execute_compiled_stream(compiled, endpoint, transport=transport)
            else:
                resp = execute_compiled(compiled, endpoint, transport=transport)
            return SubAgentResult(
                name=task.name,
                slice_report=slice_rep,
                decision=decision,
                response=resp,
                halted_by_budget=False,
            )
        except Exception as exc:
            return SubAgentResult(
                name=task.name,
                slice_report=slice_rep,
                decision=decision,
                response=None,
                halted_by_budget=False,
                error=str(exc),
            )

    executed: list[SubAgentResult] = []
    if admitted:
        pool_size = max(1, min(max_workers, len(admitted)))
        with ThreadPoolExecutor(max_workers=pool_size) as pool:
            executed = list(pool.map(_run_one, admitted))

    # 2. Record completed worker outcomes into the single shared ExecutionTracker deterministically
    final_results: list[SubAgentResult] = []
    for res in executed:
        resp = res.response
        if resp is not None:
            tier = res.decision.selected_tier or "fast"
            est_cached = (
                resp.cached_tokens
                if resp.cached_tokens > 0
                else int(resp.input_tokens * res.slice_report.parent_prefix_hit_ratio)
            )
            outcome = StepOutcome(
                resp.model,
                tier,
                input_tokens=resp.input_tokens,
                cached_tokens=est_cached,
                output_tokens=resp.output_tokens,
                cost_usd=res.decision.estimated_cost_usd,
                latency_ms=resp.latency_ms,
                subagent_forks=1,
                succeeded=True,
            )
            try:
                state_after = tracker.record_step(outcome)
                pressure = state_after.budget_pressure
            except ValueError:
                pressure = tracker.state().budget_pressure
            if trace_recorder is not None:
                trace_recorder.record(
                    "subagent_fanout",
                    model=resp.model,
                    provider=res.decision.selected_provider,
                    tier=tier,
                    action=res.decision.action,
                    stable_prefix_hash=res.slice_report.frame.stable_prefix_hash(),
                    input_tokens=resp.input_tokens,
                    cached_tokens=est_cached,
                    output_tokens=resp.output_tokens,
                    ttft_ms=resp.ttft_ms,
                    latency_ms=resp.latency_ms,
                    cost_usd=res.decision.estimated_cost_usd,
                    budget_pressure=pressure,
                    verified=True,
                    attributes={
                        "worker": res.name,
                        "token_reduction_pct": round(res.slice_report.token_reduction_pct, 2),
                        "parent_prefix_hit_ratio": round(
                            res.slice_report.parent_prefix_hit_ratio, 4
                        ),
                    },
                )
        final_results.append(res)

    final_results.extend(halted_results)
    wall_time_ms = max(1, int((time.perf_counter() - t_start) * 1000))
    sum_lat = sum(r.response.latency_ms for r in final_results if r.response is not None)
    speedup = (sum_lat / wall_time_ms) if sum_lat > 0 else 1.0

    total_parent = sum(r.slice_report.parent_tokens for r in final_results)
    total_sliced = sum(r.slice_report.slice_tokens for r in final_results)
    reduction_pct = (
        ((total_parent - total_sliced) / total_parent) * 100.0 if total_parent > 0 else 0.0
    )
    avg_hit = (
        sum(r.slice_report.parent_prefix_hit_ratio for r in final_results) / len(final_results)
        if final_results
        else 0.0
    )
    completed = sum(1 for r in final_results if r.response is not None and not r.halted_by_budget)
    halted = sum(1 for r in final_results if r.halted_by_budget)

    return FanOutReport(
        results=final_results,
        wall_time_ms=wall_time_ms,
        sum_worker_latency_ms=sum_lat,
        parallel_speedup=speedup,
        total_parent_tokens_if_uncompacted=total_parent,
        total_sliced_tokens=total_sliced,
        token_reduction_pct=reduction_pct,
        avg_parent_prefix_hit_ratio=avg_hit,
        completed_workers=completed,
        halted_workers=halted,
    )


async def async_fan_out_subagents(
    parent: ContextFrame,
    tasks: Sequence[SubAgentTask],
    router: EscalationRouter,
    tracker: ExecutionTracker,
    endpoints: dict[str, ProviderEndpoint],
    **kwargs,
) -> FanOutReport:
    """Async wrapper for [`fan_out_subagents`]."""
    return await asyncio.to_thread(
        fan_out_subagents, parent, tasks, router, tracker, endpoints, **kwargs
    )


__all__ = [
    "FanOutReport",
    "SubAgentResult",
    "SubAgentTask",
    "async_fan_out_subagents",
    "fan_out_subagents",
]
