"""Phase 9: Prefix-Cache-Safe Tool Registry & Multi-Round `AgentToolLoop`.

Executes LLM <-> Tool <-> LLM conversations while preserving `PinnedPrefix`,
canonical `ToolSet`, and `MemorySlice` immutability across every tool-call round
and enforcing typed `ExecutionBudget` limits (`max_tool_calls`, `max_steps`,
`max_cost_usd`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from ctxir._core import (
    ContextFrame,
    EscalationRouter,
    ExecutionTracker,
    RoutingDecision,
    StepOutcome,
    TaskSignals,
    ToolDef,
)
from ctxir.runtime import (
    HttpTransport,
    ProviderEndpoint,
    ProviderResponse,
    ToolCall,
    execute_compiled,
    execute_compiled_stream,
)
from ctxir.telemetry import TraceRecorder


class ToolRegistry:
    """Canonical registry mapping tool names to their `ToolDef` schemas and Python handlers."""

    def __init__(self) -> None:
        self._defs: dict[str, ToolDef] = {}
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}

    def register(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: Callable[[dict[str, Any]], Any],
    ) -> ToolRegistry:
        if name in self._defs:
            raise ValueError(f"tool `{name}` is already registered")
        self._defs[name] = ToolDef(name, description, input_schema)
        self._handlers[name] = handler
        return self

    def tool_defs(self) -> list[ToolDef]:
        """Return deterministically name-sorted `ToolDef`s for `ContextFrame.with_tool_set()`."""
        return [self._defs[k] for k in sorted(self._defs)]

    def invoke(self, call: ToolCall) -> tuple[str, bool]:
        """Execute `call` and return `(canonical_json_output, succeeded)`."""
        handler = self._handlers.get(call.name)
        if handler is None:
            return (
                json.dumps({"error": f"unknown tool `{call.name}`"}, sort_keys=True),
                False,
            )
        try:
            res = handler(call.arguments)
            if isinstance(res, str):
                return res, True
            return json.dumps(res, sort_keys=True), True
        except Exception as exc:
            return json.dumps({"error": str(exc)}, sort_keys=True), False


@dataclass(frozen=True)
class ToolLoopResult:
    """Audit summary returned by [`AgentToolLoop.run`]."""

    final_frame: ContextFrame
    final_text: str
    rounds: int
    total_tool_calls: int
    executed_tools: list[str]
    responses: list[ProviderResponse]
    decisions: list[RoutingDecision]
    halted_by_budget: bool


class AgentToolLoop:
    """Prefix-cache-safe multi-round tool-calling loop over `ContextFrame`."""

    def __init__(
        self,
        registry: ToolRegistry,
        router: EscalationRouter,
        tracker: ExecutionTracker,
        endpoints: dict[str, ProviderEndpoint],
        *,
        transport: HttpTransport | None = None,
        stream: bool = False,
        trace_recorder: TraceRecorder | None = None,
    ) -> None:
        self.registry = registry
        self.router = router
        self.tracker = tracker
        self.endpoints = dict(endpoints)
        self.transport = transport
        self.stream = stream
        self.trace_recorder = trace_recorder

    def run(
        self,
        frame: ContextFrame,
        user_prompt: str,
        *,
        tool_set_id: str = "registered-tools",
        attach_tools: bool = True,
        complexity_score: float = 0.35,
        max_rounds: int = 4,
        max_tokens: int = 512,
        ephemeral_id: str | None = None,
        ephemeral_text: str | None = None,
    ) -> ToolLoopResult:
        working = frame
        if attach_tools and tool_set_id not in working.ordered_block_ids():
            tools = self.registry.tool_defs()
            if tools:
                working = working.with_tool_set(tool_set_id, tools)

        working = working.with_turn("loop-user-0", "user", user_prompt)
        if ephemeral_id and ephemeral_text:
            working = working.upsert_ephemeral(ephemeral_id, ephemeral_text)

        responses: list[ProviderResponse] = []
        decisions: list[RoutingDecision] = []
        executed_tools: list[str] = []
        total_tool_calls = 0
        halted = False
        last_frame: ContextFrame | None = None
        last_tier: str | None = None

        for rnd in range(max_rounds):
            predicted_hit = (
                last_frame.compare_prefix(working).prefix_hit_ratio
                if last_frame is not None
                else 0.0
            )
            signals = TaskSignals(
                complexity_score=complexity_score,
                requires_tools=True,
                cached_tier=last_tier,
                cached_prefix_ratio=predicted_hit,
            )
            decision = self.router.decide(working, signals, self.tracker)
            decisions.append(decision)
            if not decision.can_execute:
                halted = True
                break

            compiled = decision.compile_for_frame(working, max_tokens=max_tokens)
            assert compiled is not None
            provider = decision.selected_provider
            assert provider is not None
            endpoint = self.endpoints[provider]

            if self.stream:
                resp = execute_compiled_stream(compiled, endpoint, transport=self.transport)
            else:
                resp = execute_compiled(compiled, endpoint, transport=self.transport)
            responses.append(resp)

            tier = decision.selected_tier or "fast"
            n_calls = len(resp.tool_calls)
            est_cached = (
                resp.cached_tokens
                if resp.cached_tokens > 0
                else int(resp.input_tokens * predicted_hit)
            )

            outcome = StepOutcome(
                resp.model,
                tier,
                input_tokens=resp.input_tokens,
                cached_tokens=est_cached,
                output_tokens=resp.output_tokens,
                cost_usd=decision.estimated_cost_usd,
                latency_ms=resp.latency_ms,
                tool_calls=n_calls,
                succeeded=True,
            )
            try:
                state_after = self.tracker.record_step(outcome)
                pressure = state_after.budget_pressure
            except ValueError:
                halted = True
                pressure = self.tracker.state().budget_pressure

            if self.trace_recorder is not None:
                self.trace_recorder.record(
                    "tool_loop_round",
                    model=resp.model,
                    provider=provider,
                    tier=tier,
                    action=decision.action,
                    stable_prefix_hash=working.stable_prefix_hash(),
                    input_tokens=resp.input_tokens,
                    cached_tokens=est_cached,
                    output_tokens=resp.output_tokens,
                    ttft_ms=resp.ttft_ms,
                    latency_ms=resp.latency_ms,
                    cost_usd=decision.estimated_cost_usd,
                    budget_pressure=pressure,
                    verified=True,
                    attributes={"round": rnd, "tool_calls": [tc.name for tc in resp.tool_calls]},
                )

            last_frame = working
            last_tier = tier

            if halted or not resp.tool_calls:
                if resp.text:
                    working = working.with_turn(f"loop-asst-{rnd}", "assistant", resp.text)
                break

            # Append assistant tool-request summary + each tool result as append-only Turn blocks
            call_summary = resp.text.strip() or "; ".join(
                f"[tool_call {tc.name}({tc.raw_arguments})]" for tc in resp.tool_calls
            )
            working = working.with_turn(f"loop-asst-{rnd}", "assistant", call_summary)

            for tc_idx, tc in enumerate(resp.tool_calls):
                tool_output, _ok = self.registry.invoke(tc)
                executed_tools.append(tc.name)
                total_tool_calls += 1
                working = working.with_turn(
                    f"loop-tool-{rnd}-{tc_idx}",
                    "tool",
                    tool_output,
                    tool_call_id=tc.id,
                    name=tc.name,
                )

        final_text = responses[-1].text if responses else ""
        return ToolLoopResult(
            final_frame=working,
            final_text=final_text,
            rounds=len(responses),
            total_tool_calls=total_tool_calls,
            executed_tools=executed_tools,
            responses=responses,
            decisions=decisions,
            halted_by_budget=halted,
        )


__all__ = ["AgentToolLoop", "ToolLoopResult", "ToolRegistry"]
